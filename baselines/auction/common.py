"""Klasik görev dağılımı yöntemlerinin ortak parçaları.

Politikalar yalnızca her ajanın kendi bildiklerini kullanır: drone kendi
algıladığı otları, robot kendisine ulaşan raporları, kendi penceresinde gördüğü
ilaçlanmış hücreleri ve kanaldan ulaşan mesajları. Gerçek ot haritasına
(``env.field``, ``env.weed_mask``) hiçbir politika bakmaz.

Koordinasyon mesajları ortamın kendi kanalından (``env.channel``) geçer. Bu
sayede drone raporlarıyla aynı kayıp modeline uğrar ve bölüm özetindeki
``messages_sent`` / ``messages_lost`` sayaçlarına dahil olur.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from sim.comms import Message
from sim.weed_env import DOWN, LEFT, RIGHT, SPRAY, STAY, UP, WeedEnv

Cell = tuple[int, int]


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def step_towards(position: Cell, target: Cell) -> int:
    """Hedefe bir adım yaklaştıran eylem; önce uzak olan eksende ilerler."""
    dr, dc = target[0] - position[0], target[1] - position[1]
    if dr == 0 and dc == 0:
        return STAY
    if abs(dr) >= abs(dc):
        return DOWN if dr > 0 else UP
    return RIGHT if dc > 0 else LEFT


def scan_waypoints(rows: tuple[int, int], width: int, radius: int, start: Cell) -> list[Cell]:
    """``rows`` bandını (yarı açık) şerit şerit tarayan dönüş noktaları.

    Şerit aralığı algılama genişliğidir (2r + 1), böylece bant boşluk
    kalmadan taranır. Dört köşeden başlangıca en yakın olanından başlanır.
    """
    r0, r1 = rows
    swath = 2 * radius + 1
    lanes = sorted({min(r, max(r0, r1 - 1 - radius)) for r in range(r0 + radius, r1 + radius, swath)})
    left, right = min(radius, width - 1), max(0, width - 1 - radius)
    options = []
    for lane_order in (lanes, lanes[::-1]):
        for first, second in ((left, right), (right, left)):
            points = []
            for i, row in enumerate(lane_order):
                ends = (first, second) if i % 2 == 0 else (second, first)
                points += [(row, ends[0]), (row, ends[1])]
            options.append(points)
    return min(options, key=lambda points: manhattan(points[0], start))


class TeamPolicy(ABC):
    """Drone'lar bandını tarar, robotları alt sınıf yönetir.

    Kullanım:
        policy.reset(env)            # env.reset() sonrasında
        env.step(policy.act())
    """

    name = "team"

    def reset(self, env: WeedEnv) -> None:
        self.env = env
        self.n_drones = env.config.n_drones
        self.n_robots = env.config.n_robots
        self.shape = (env.height, env.width)
        # Robotun ilaçlandığını bildiği hücreler (kendi gördüğü + duyduğu)
        self.done = np.zeros((self.n_robots, *self.shape), dtype=bool)
        edges = np.linspace(0, env.height, self.n_drones + 1).astype(int)
        self._routes = [
            scan_waypoints(
                (int(edges[i]), int(edges[i + 1])),
                env.width,
                env.config.detection_radius,
                self._position(i),
            )
            for i in range(self.n_drones)
        ]

    # ---------------------------------------------------------------- yerel bilgi
    def _position(self, agent: int) -> Cell:
        row, col = self.env.positions[agent]
        return int(row), int(col)

    def robot_position(self, j: int) -> Cell:
        return self._position(self.n_drones + j)

    def robot_battery(self, j: int) -> float:
        return float(self.env.battery[self.n_drones + j])

    def travel_cost(self, distance):
        return distance * self.env.config.robot_move_cost

    def known_open(self, j: int) -> np.ndarray:
        """j robotunun bildiği ve ilaçlandığını bilmediği ot hücreleri."""
        return self.env.robot_known_weed[j] & ~self.done[j]

    def transmit(self, messages: list[Message]) -> list[Message]:
        return self.env.channel.transmit(messages)

    # ---------------------------------------------------------------- eylem
    def act(self) -> dict[str, int]:
        for j in range(self.n_robots):
            self.done[j] |= self.env.seen_sprayed[self.n_drones + j]
        targets = self.robot_targets()
        actions = {drone: self._scan(i) for i, drone in enumerate(self.env.drones)}
        for j, robot in enumerate(self.env.robots):
            target = targets[j]
            if target is None:
                actions[robot] = STAY
            elif self.robot_position(j) == target:
                actions[robot] = SPRAY
            else:
                actions[robot] = step_towards(self.robot_position(j), target)
        return actions

    def _scan(self, i: int) -> int:
        position, route = self._position(i), self._routes[i]
        while route and route[0] == position:
            route.pop(0)
        return step_towards(position, route[0]) if route else STAY

    @abstractmethod
    def robot_targets(self) -> list[Cell | None]:
        """Her robot için gidilecek (ve varınca ilaçlanacak) hücre."""


class IndependentNearestPolicy(TeamPolicy):
    """Koordinasyonsuz referans: her robot bildiği en yakın ota gider.

    Robotlar birbirine mesaj göndermez; koordinasyonun katkısını ölçmek içindir.
    """

    name = "independent_nearest"

    def robot_targets(self):
        targets = []
        for j in range(self.n_robots):
            cells = np.argwhere(self.known_open(j))
            if len(cells) == 0:
                targets.append(None)
                continue
            distance = np.abs(cells - self.robot_position(j)).sum(axis=1)
            targets.append(tuple(int(v) for v in cells[np.argmin(distance)]))
        return targets

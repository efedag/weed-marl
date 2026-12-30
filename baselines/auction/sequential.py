"""Sıralı (tek ürünlü) açık artırma.

Her drone kendi bulduğu otların satıcısıdır ve her adımda tek bir otu açık
artırmaya çıkarır. Bir adımdaki mesajlar:

1. İlan   drone → robotlar : açık artırmadaki hücre
2. Durum  robot → drone'lar: teklif (ilanı aldıysa), iş kuyruğu, biten hücreler
3. Atama  drone → kazanan  : en düşük maliyetli teklifin sahibi

Teklif, otu robotun kuyruğunda en uygun yere eklemenin ek maliyetidir (yol +
ilaçlama), kalan batarya oranına bölünür: aynı uzaklıkta bataryası dolu robot
kazanır.

Mesaj kaybı:
- Drone yalnızca eline ulaşan teklifleri karşılaştırır; yakın robotun mesajı
  kaybolursa ot uzaktaki robota gidebilir.
- Atama kaybolursa robot işi bilmez; drone bunu robotun sonraki durum
  mesajından anlayıp otu yeniden açar. Robottan ``award_timeout`` adım haber
  alınamazsa ot yine yeniden açılır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from baselines.auction.common import Cell, TeamPolicy, manhattan
from sim.comms import Message


@dataclass(frozen=True)
class Announcement:
    cell: Cell


@dataclass(frozen=True)
class RobotStatus:
    queue: tuple[Cell, ...]
    done: np.ndarray
    bid: float | None = None


@dataclass(frozen=True)
class Award:
    cell: Cell


@dataclass
class _Auctioneer:
    """Bir drone'un satıcı olarak tuttuğu bilgiler."""

    first_seen: np.ndarray  # hücrenin ilk algılandığı adım
    done: np.ndarray
    awarded: dict[Cell, tuple[int, int]] = field(default_factory=dict)  # hücre → (robot, adım)
    queues: dict[int, tuple[Cell, ...]] = field(default_factory=dict)  # robotların son kuyruğu


class SequentialAuctionPolicy(TeamPolicy):
    name = "sequential_auction"

    def __init__(self, max_queue: int = 20, award_timeout: int = 50):
        if max_queue < 1 or award_timeout < 1:
            raise ValueError("max_queue ve award_timeout en az 1 olmalı")
        self.max_queue = max_queue
        self.award_timeout = award_timeout

    def reset(self, env):
        super().reset(env)
        self.queues: list[list[Cell]] = [[] for _ in range(self.n_robots)]
        self.auctioneers = [
            _Auctioneer(
                first_seen=np.full(self.shape, np.iinfo(np.int64).max, dtype=np.int64),
                done=np.zeros(self.shape, dtype=bool),
            )
            for _ in range(self.n_drones)
        ]

    # ---------------------------------------------------------------- satıcı (drone)
    def _next_item(self, i: int, step: int) -> Cell | None:
        """Drone i'nin sahipsiz otlarından en önce bulduğu."""
        seller = self.auctioneers[i]
        seller.done |= self.env.seen_sprayed[i]
        weed = self.env.drone_weed[i]
        seller.first_seen[weed & (seller.first_seen > step)] = step

        for cell, (_, award_step) in list(seller.awarded.items()):
            if seller.done[cell] or step - award_step > self.award_timeout:
                del seller.awarded[cell]

        open_mask = weed & ~seller.done
        for cell in seller.awarded:
            open_mask[cell] = False
        for queue in seller.queues.values():
            for cell in queue:
                open_mask[cell] = False
        cells = np.argwhere(open_mask)
        if len(cells) == 0:
            return None
        order = np.argmin(seller.first_seen[cells[:, 0], cells[:, 1]])
        return tuple(int(v) for v in cells[order])

    def _receive_status(self, i: int, j: int, status: RobotStatus, step: int) -> None:
        seller = self.auctioneers[i]
        seller.done |= status.done
        seller.queues[j] = status.queue
        for cell, (robot, _) in list(seller.awarded.items()):
            if robot != j:
                continue
            if cell in status.queue:
                seller.awarded[cell] = (j, step)  # robot işi hâlâ üstleniyor
            else:
                del seller.awarded[cell]  # atama ulaşmamış ya da iş bitmiş

    # ---------------------------------------------------------------- teklif (robot)
    def _route_cost(self, j: int, queue: list[Cell]) -> float:
        cost, position = 0.0, self.robot_position(j)
        for target in queue:
            cost += self.travel_cost(manhattan(position, target)) + self.env.config.spray_cost
            position = target
        return cost

    def _cheapest_insertion(self, j: int, cell: Cell) -> tuple[float, int]:
        """(yeni kuyruğun toplam maliyeti, eklenecek yer)."""
        queue = self.queues[j]
        return min(
            (self._route_cost(j, [*queue[:place], cell, *queue[place:]]), place)
            for place in range(len(queue) + 1)
        )

    def bid(self, j: int, cell: Cell) -> float | None:
        """Hücreyi kuyruğa eklemenin ek maliyeti; yapılamıyorsa None."""
        queue = self.queues[j]
        if len(queue) >= self.max_queue or cell in queue or self.done[j][cell]:
            return None
        total, _ = self._cheapest_insertion(j, cell)
        battery = self.robot_battery(j)
        if total > battery:
            return None
        return (total - self._route_cost(j, queue)) / (battery / self.env.config.robot_battery)

    # ---------------------------------------------------------------- tur
    def robot_targets(self):
        env, step = self.env, self.env.step_count
        for j in range(self.n_robots):
            self.queues[j] = [cell for cell in self.queues[j] if not self.done[j][cell]]

        # 1. İlan
        items = [self._next_item(i, step) for i in range(self.n_drones)]
        heard: dict[tuple[int, int], Cell] = {}
        announcements = [
            Message(env.drones[i], robot, step, (i, j, Announcement(item)))
            for i, item in enumerate(items)
            if item is not None
            for j, robot in enumerate(env.robots)
        ]
        for message in self.transmit(announcements):
            i, j, announcement = message.payload
            heard[(i, j)] = announcement.cell

        # 2. Durum ve teklif
        statuses = []
        for j, robot in enumerate(env.robots):
            for i, drone in enumerate(env.drones):
                cell = heard.get((i, j))
                bid = None if cell is None else self.bid(j, cell)
                status = RobotStatus(tuple(self.queues[j]), self.done[j].copy(), bid)
                statuses.append(Message(robot, drone, step, (i, j, status)))
        bids: list[dict[int, float]] = [{} for _ in range(self.n_drones)]
        for message in self.transmit(statuses):
            i, j, status = message.payload
            self._receive_status(i, j, status, step)
            if status.bid is not None:
                bids[i][j] = status.bid

        # 3. Atama
        awards = []
        for i, item in enumerate(items):
            seller = self.auctioneers[i]
            taken = any(item in queue for queue in seller.queues.values())
            if item is None or not bids[i] or taken or seller.done[item]:
                continue
            winner = min(bids[i], key=lambda j: (bids[i][j], j))
            seller.awarded[item] = (winner, step)
            awards.append(Message(env.drones[i], env.robots[winner], step, (winner, Award(item))))
        for message in self.transmit(awards):
            j, award = message.payload
            queue = self.queues[j]
            if award.cell not in queue and len(queue) < self.max_queue and not self.done[j][award.cell]:
                queue.insert(self._cheapest_insertion(j, award.cell)[1], award.cell)

        return [queue[0] if queue else None for queue in self.queues]

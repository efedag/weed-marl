"""Consensus-Based Bundle Algorithm (CBBA).

Choi, Brunet, How (2009), "Consensus-Based Decentralized Auctions for Robust
Task Allocation", IEEE T-RO 25(4). Tasarım kararları: ``docs/cbba_design.md``.

Her robot iki aşamayı her adımda bir kez çalıştırır:

1. Paket kurma: bildiği otlardan en fazla ``max_bundle`` tanesini, en yüksek
   marjinal kazançla sıralı bir yola ekler. Yalnızca teklifi, bildiği en yüksek
   teklifi geçen otları alabilir.
2. Uzlaşma: kazanan teklifler (y), kazananlar (z), zaman damgaları (s) ve biten
   hücreler diğer robotlara ``env.channel`` üzerinden gönderilir. Ulaşan
   mesajlar makaledeki karar tablosuna (Tablo I) göre işlenir.

Mesaj kaybolursa robot eski bilgisiyle devam eder; iki robot aynı otu üstlenmiş
olabilir ve çakışma ilk ulaşan mesajda çözülür.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from baselines.auction.common import Cell, TeamPolicy
from sim.comms import Message

NONE = -1  # kazanan yok


@dataclass(frozen=True)
class BidMessage:
    sender: int
    bids: np.ndarray  # y: (H, W) kazanan teklif
    winners: np.ndarray  # z: (H, W) kazanan robot, NONE = yok
    stamps: np.ndarray  # s: (n_robots,) her robottan son bilgi alınan adım
    done: np.ndarray  # (H, W) ilaçlandığı bilinen hücreler


def consensus_masks(me, sender, y_i, z_i, s_i, y_k, z_k, s_k):
    """CBBA karar tablosu; (update, reset) maskeleri, kalanlar "leave".

    i = alıcı (``me``), k = gönderen. m ve n, i ve k dışındaki robotlardır.
    Eşit tekliflerde küçük numaralı robot kazanır.
    """
    i, k = me, sender
    # Son eleman NONE (-1) indeksi içindir
    newer = np.append(s_k > s_i, False)  # k'nin o robot hakkındaki bilgisi daha yeni
    older = np.append(s_i > s_k, False)

    k_says_k, k_says_i, k_says_none = z_k == k, z_k == i, z_k == NONE
    k_says_m = ~(k_says_k | k_says_i | k_says_none)
    i_says_i, i_says_k, i_says_none = z_i == i, z_i == k, z_i == NONE
    i_says_n = ~(i_says_i | i_says_k | i_says_none)
    same_other = i_says_n & (z_i == z_k)
    diff_other = i_says_n & (z_i != z_k)

    higher = (y_k > y_i) | ((y_k == y_i) & (z_k < z_i))
    newer_zk, newer_zi, older_zk = newer[z_k], newer[z_i], older[z_k]

    update = (
        # k "ben kazandım" diyor
        (k_says_k & i_says_i & higher)
        | (k_says_k & (i_says_k | i_says_none))
        | (k_says_k & i_says_n & (newer_zi | higher))
        # k "m kazandı" diyor
        | (k_says_m & i_says_i & newer_zk & higher)
        | (k_says_m & i_says_k & newer_zk)
        | (k_says_m & same_other & newer_zk)
        | (k_says_m & diff_other & newer_zk & (newer_zi | higher))
        | (k_says_m & i_says_none & newer_zk)
        # k "kimse kazanmadı" diyor
        | (k_says_none & i_says_k)
        | (k_says_none & i_says_n & newer_zi)
    )
    reset = (
        (k_says_i & i_says_k)
        | (k_says_i & i_says_n & newer_zi)
        | (k_says_m & i_says_k & ~newer_zk)
        | (k_says_m & diff_other & newer_zi & older_zk)
    )
    return update, reset


class CBBAAgent:
    """Tek robotun CBBA durumu. Yalnızca kendi bilgisini ve gelen mesajları görür."""

    def __init__(self, index, n_robots, shape, max_bundle, discount, move_cost=1.0, spray_cost=1.0):
        self.index = index
        self.shape = shape
        self.max_bundle = max_bundle
        self.discount = discount
        self.move_cost = move_cost
        self.spray_cost = spray_cost
        self.bids = np.zeros(shape, dtype=np.float64)  # y
        self.winners = np.full(shape, NONE, dtype=np.int64)  # z
        self.stamps = np.full(n_robots, -1, dtype=np.int64)  # s
        self.done = np.zeros(shape, dtype=bool)
        self.path: list[Cell] = []

    # ---------------------------------------------------------------- 1. paket kurma
    def build_bundle(self, position: Cell, battery: float, known: np.ndarray, step: int) -> None:
        """Paketi baştan kurar.

        Teklif, otun ilaçlanacağı mutlak zamana göre indirimli ödülün marjinal
        artışıdır (λ^t). Mutlak zaman kullanıldığı için planına uyan robotun
        teklifi değişmez. Azalan marjinal kazanç koşulu, sonraki tekliflerin
        öncekini geçememesiyle sağlanır.
        """
        self._drop(self.winners == self.index)
        self._drop(self.done)
        self.path = []
        cells = np.argwhere(known & ~self.done)
        if len(cells) == 0:
            return
        rows, cols = cells[:, 0], cells[:, 1]
        rival_bids, rivals = self.bids[rows, cols], self.winners[rows, cols]
        free = np.ones(len(cells), dtype=bool)
        cap = np.inf
        while len(self.path) < self.max_bundle:
            gain, slot, cost = self._marginal_gains(position, cells, step)
            bid = np.minimum(gain, cap)
            wins = (bid > rival_bids) | ((bid == rival_bids) & (self.index < rivals))
            valid = free & wins & (cost <= battery) & (bid > 0)
            if not valid.any():
                break
            best = int(np.argmax(np.where(valid, gain, -np.inf)))
            cell = (int(rows[best]), int(cols[best]))
            self.path.insert(int(slot[best]), cell)
            self.bids[cell] = cap = float(bid[best])
            self.winners[cell] = self.index
            free[best] = False

    def _marginal_gains(self, position, cells, step):
        """Her aday için en iyi ekleme yeri: (kazanç, yer, yolun toplam batarya maliyeti)."""
        stops = np.array([position, *self.path], dtype=np.int64)
        n = len(self.path)
        legs = np.abs(np.diff(stops, axis=0)).sum(axis=1)  # duraklar arası uzaklık
        # Durağa varış: önceki yollar + önceki duraklardaki ilaçlamalar
        finish = step + np.concatenate([[0], np.cumsum(legs + 1)])
        to_stop = np.abs(cells[:, None, :] - stops[None, :, :]).sum(axis=2)  # (aday, n + 1)

        new_finish = finish[None, :] + to_stop + 1
        delay = to_stop + 1.0
        extra = to_stop.astype(np.float64)
        if n:
            delay[:, :n] += to_stop[:, 1:] - legs
            extra[:, :n] += to_stop[:, 1:] - legs
        values = self.discount ** finish[1:].astype(np.float64)
        later = np.concatenate([np.cumsum(values[::-1])[::-1], [0.0]])  # yerden sonraki işler
        gains = self.discount**new_finish - (1.0 - self.discount**delay) * later

        slot = np.argmax(gains, axis=1)
        pick = np.arange(len(cells)), slot
        cost = self.move_cost * (legs.sum() + extra[pick]) + self.spray_cost * (n + 1)
        return gains[pick], slot, cost

    # ---------------------------------------------------------------- 2. uzlaşma
    def message(self) -> BidMessage:
        return BidMessage(
            self.index, self.bids.copy(), self.winners.copy(), self.stamps.copy(), self.done.copy()
        )

    def receive(self, message: BidMessage, step: int) -> None:
        k = message.sender
        update, reset = consensus_masks(
            self.index, k,
            self.bids, self.winners, self.stamps,
            message.bids, message.winners, message.stamps,
        )
        self.bids[update] = message.bids[update]
        self.winners[update] = message.winners[update]
        self._drop(reset)
        others = np.arange(len(self.stamps)) != self.index
        self.stamps[others] = np.maximum(self.stamps, message.stamps)[others]
        self.stamps[k] = step
        self.done |= message.done
        self._drop(self.done)
        # Kaybedilen ottan sonraki işler, o ota göre değerlendiği için bırakılır
        for position, cell in enumerate(self.path):
            if self.winners[cell] != self.index:
                for released in self.path[position:]:
                    if self.winners[released] == self.index:
                        self.bids[released] = 0.0
                        self.winners[released] = NONE
                self.path = self.path[:position]
                break

    def _drop(self, mask: np.ndarray) -> None:
        self.bids[mask] = 0.0
        self.winners[mask] = NONE


class CBBAPolicy(TeamPolicy):
    name = "cbba"

    def __init__(self, max_bundle: int = 5, discount: float = 0.95):
        if max_bundle < 1:
            raise ValueError("max_bundle en az 1 olmalı")
        if not 0.0 < discount < 1.0:
            raise ValueError("discount (0, 1) aralığında olmalı")
        self.max_bundle = max_bundle
        self.discount = discount

    def reset(self, env):
        super().reset(env)
        c = env.config
        self.robots = [
            CBBAAgent(
                j, self.n_robots, self.shape, self.max_bundle, self.discount,
                c.robot_move_cost, c.spray_cost,
            )
            for j in range(self.n_robots)
        ]

    def _build(self, j: int) -> None:
        self.robots[j].build_bundle(
            self.robot_position(j),
            self.robot_battery(j),
            self.env.robot_known_weed[j],
            self.env.step_count,
        )

    def robot_targets(self):
        env, step = self.env, self.env.step_count
        for j, robot in enumerate(self.robots):
            robot.done |= self.done[j]
            self._build(j)

        outgoing = [robot.message() for robot in self.robots]
        messages = [
            Message(env.robots[k], env.robots[j], step, (j, outgoing[k]))
            for k in range(self.n_robots)
            for j in range(self.n_robots)
            if j != k
        ]
        for message in self.transmit(messages):
            j, bids = message.payload
            self.robots[j].receive(bids, step)

        targets = []
        for j, robot in enumerate(self.robots):
            self.done[j] |= robot.done
            if not robot.path:
                self._build(j)  # ilk işini kaybeden robot adımı boş geçirmesin
            targets.append(robot.path[0] if robot.path else None)
        return targets

"""Bölüm sonu ölçüm ve metrik hesaplama modülü.

Tamamlanma süresi (adım), ilaçlanan ot oranı (%), ilaçlanan alan oranı (%),
toplam yol ve gönderilen/kaybolan mesaj sayılarını hesaplar ve raporlar.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

CLASS_WEED = 2


def compute_path_length(positions: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Ardışık konum dizisinden toplam Öklid/adım yol uzunluğunu hesaplar."""
    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    diffs = np.diff(arr, axis=0)
    step_lengths = np.linalg.norm(diffs, axis=1)
    return float(np.sum(step_lengths))


@dataclass
class EpisodeMetrics:
    """Tek bir bölüm (episode) için standart metrik özeti."""

    completion_steps: int
    sprayed_weed_rate_pct: float
    sprayed_area_rate_pct: float
    total_path_length: float
    messages_sent: int
    messages_lost: int
    messages_delivered: int
    message_loss_rate_pct: float
    true_positive_sprays: int = 0
    false_positive_sprays: int = 0
    total_weeds: int = 0
    total_cells: int = 0
    per_agent_path_length: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        lines = [
            "=== Bölüm Sonu Ölçüm Raporu ===",
            f"Tamamlanma süresi (adım): {self.completion_steps}",
            f"İlaçlanan ot oranı (%): {self.sprayed_weed_rate_pct:.2f}% ({self.true_positive_sprays}/{self.total_weeds})",
            f"İlaçlanan alan oranı (%): {self.sprayed_area_rate_pct:.2f}%",
            f"Toplam yol: {self.total_path_length:.2f}",
            (
                f"Mesajlar: gönderilen={self.messages_sent}, "
                f"kaybolan={self.messages_lost}, "
                f"ulaşan={self.messages_delivered} "
                f"(kayıp oranı={self.message_loss_rate_pct:.2f}%)"
            ),
        ]
        if self.per_agent_path_length:
            agent_str = ", ".join(
                f"{k}={v:.2f}" for k, v in self.per_agent_path_length.items()
            )
            lines.append(f"Ajan bazlı yol: {agent_str}")
        return "\n".join(lines)


class MetricsCollector:
    """Bölüm boyunca olayları toplayıp bölüm sonunda EpisodeMetrics üretir."""

    def __init__(self, grid: np.ndarray) -> None:
        arr = np.asarray(grid)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError("grid boş olmayan 2D bir matris olmalıdır.")
        self.grid = arr
        self.total_cells = int(arr.size)
        self.weed_mask = arr == CLASS_WEED
        self.total_weeds = int(np.sum(self.weed_mask))
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.sprayed_mask = np.zeros(self.grid.shape, dtype=bool)
        self.agent_trajectories: dict[str, list[tuple[float, float]]] = {}
        self.messages_sent = 0
        self.messages_lost = 0

    def record_step(
        self,
        step_count: int | None = None,
        agent_positions: Mapping[str, Sequence[float]] | None = None,
        sprayed_cells: Sequence[tuple[int, int]] | np.ndarray | None = None,
        messages_sent: int = 0,
        messages_lost: int = 0,
    ) -> None:
        if step_count is not None:
            self.steps = int(step_count)
        else:
            self.steps += 1

        if agent_positions:
            for agent_id, pos in agent_positions.items():
                coords = (float(pos[0]), float(pos[1]))
                self.agent_trajectories.setdefault(agent_id, []).append(coords)

        if sprayed_cells is not None:
            sprayed_arr = np.asarray(sprayed_cells)
            if sprayed_arr.ndim == 2 and sprayed_arr.shape == self.grid.shape and sprayed_arr.dtype == bool:
                self.sprayed_mask |= sprayed_arr
            elif sprayed_arr.size > 0:
                coords_2d = sprayed_arr.reshape(-1, 2)
                for r, c in coords_2d:
                    r_i, c_i = int(r), int(c)
                    if 0 <= r_i < self.grid.shape[0] and 0 <= c_i < self.grid.shape[1]:
                        self.sprayed_mask[r_i, c_i] = True

        self.messages_sent += int(messages_sent)
        self.messages_lost += int(messages_lost)

    def finalize(
        self,
        completion_steps: int | None = None,
        messages_sent: int | None = None,
        messages_lost: int | None = None,
    ) -> EpisodeMetrics:
        steps = self.steps if completion_steps is None else int(completion_steps)
        sent = self.messages_sent if messages_sent is None else int(messages_sent)
        lost = self.messages_lost if messages_lost is None else int(messages_lost)

        if lost > sent and sent > 0:
            raise ValueError(f"messages_lost ({lost}) messages_sent ({sent}) değerinden büyük olamaz.")

        delivered = max(0, sent - lost)
        loss_rate_pct = (lost / sent * 100.0) if sent > 0 else 0.0

        tp_sprays = int(np.sum(self.sprayed_mask & self.weed_mask))
        fp_sprays = int(np.sum(self.sprayed_mask & (~self.weed_mask)))
        total_sprayed_cells = int(np.sum(self.sprayed_mask))

        sprayed_weed_rate_pct = (
            (tp_sprays / self.total_weeds * 100.0) if self.total_weeds > 0 else 0.0
        )
        sprayed_area_rate_pct = (
            (total_sprayed_cells / self.total_cells * 100.0) if self.total_cells > 0 else 0.0
        )

        per_agent_path: dict[str, float] = {}
        total_path = 0.0
        for agent_id, traj in self.agent_trajectories.items():
            path_len = compute_path_length(traj)
            per_agent_path[agent_id] = path_len
            total_path += path_len

        return EpisodeMetrics(
            completion_steps=steps,
            sprayed_weed_rate_pct=round(sprayed_weed_rate_pct, 4),
            sprayed_area_rate_pct=round(sprayed_area_rate_pct, 4),
            total_path_length=round(total_path, 4),
            messages_sent=sent,
            messages_lost=lost,
            messages_delivered=delivered,
            message_loss_rate_pct=round(loss_rate_pct, 4),
            true_positive_sprays=tp_sprays,
            false_positive_sprays=fp_sprays,
            total_weeds=self.total_weeds,
            total_cells=self.total_cells,
            per_agent_path_length=per_agent_path if per_agent_path else None,
        )
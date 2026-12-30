"""Klasik görev dağılımı yöntemlerini YAML ayarıyla koşturur.

    python -m experiments.run_auction --config experiments/configs/auction_period4.yaml

``<output_dir>/episodes.csv`` her bölümü, ``<output_dir>/summary.csv`` koşul
başına ortalama ve %95 güven aralığını içerir.
"""

from __future__ import annotations

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from baselines.auction import make_policy
from detector.simulated_detector import SimulatedWeedDetector
from sim.weed_env import WeedEnv, WeedEnvConfig

METRICS = [
    "weed_sprayed_pct",
    "sprayed_area_pct",
    "unnecessary_sprays",
    "steps",
    "robot_path",
    "messages_sent",
    "loss_pct",
]


class DetectorAdapter:
    """SimulatedWeedDetector'ı ortamın ``detect(true_labels, rng)`` arayüzüne bağlar."""

    def __init__(self, error_rate: float):
        self._detector = SimulatedWeedDetector(error_rate=error_rate)

    def detect(self, true_labels, rng):
        result = self._detector.detect(true_labels, seed=int(rng.integers(2**32)))
        return result.predicted_grid, result.confidence


def run_episode(job: dict) -> dict:
    env = WeedEnv(
        WeedEnvConfig(
            grid_path=job["grid"],
            channel=job["channel"],
            channel_params=job["params"],
            **job["env"],
        ),
        detector=DetectorAdapter(job["detector_error"]) if job["detector_error"] else None,
    )
    env.reset(seed=job["seed"])
    policy = make_policy(job["method"])
    policy.reset(env)
    infos = {}
    while env.agents:
        *_, infos = env.step(policy.act())
    episode = infos["robot_0"]["episode"]
    return {
        "experiment": job["experiment"],
        "method": job["method"],
        "condition": job["condition"],
        "detector_error": job["detector_error"],
        "grid": Path(job["grid"]).stem.replace("_gt_64x64", ""),
        "seed": job["seed"],
        "weeds_total": episode["weeds_total"],
        "weed_sprayed_pct": 100 * episode["weed_sprayed_ratio"],
        "sprayed_area_pct": 100 * episode["sprayed_area_ratio"],
        "unnecessary_sprays": episode["unnecessary_sprays"],
        "completed": episode["completion_step"] is not None,
        "steps": episode["steps"],
        "robot_path": sum(episode["path_length"][robot] for robot in env.robots),
        "messages_sent": episode["messages_sent"],
        "loss_pct": 100 * episode["messages_lost"] / max(1, episode["messages_sent"]),
    }


def build_jobs(config: dict) -> list[dict]:
    jobs = []
    for experiment in config["experiments"]:
        names = experiment.get("channels", list(config["channels"]))
        for name, error, grid, method, seed in itertools.product(
            names,
            experiment["detector_errors"],
            config["grids"],
            config["methods"],
            config["seeds"],
        ):
            jobs.append(
                {
                    "experiment": experiment["name"],
                    "env": experiment["env"],
                    "condition": name,
                    **config["channels"][name],
                    "detector_error": float(error),
                    "grid": grid,
                    "method": method,
                    "seed": int(seed),
                }
            )
    return jobs


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """Koşul başına ortalama ve %95 güven aralığı.

    Önce her tohumda tarlaların ortalaması alınır; aralık tohumlar arası
    değişimden hesaplanır (t dağılımı yerine 1.96 · standart hata).
    """
    keys = ["experiment", "condition", "detector_error", "method"]
    per_seed = episodes.groupby([*keys, "seed"], sort=False)[[*METRICS, "completed"]].mean()
    groups = per_seed.groupby(keys, sort=False)
    mean = groups.mean()
    half = 1.96 * groups.std(ddof=1) / np.sqrt(groups.count())
    table = mean.copy()
    for metric in METRICS:
        table[f"{metric}_ci95"] = half[metric]
    table["completed"] = mean["completed"]
    table["episodes"] = episodes.groupby(keys, sort=False).size()
    return table.round(3).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/auction_period4.yaml"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    jobs = build_jobs(config)
    with ProcessPoolExecutor(args.workers) as pool:
        episodes = pd.DataFrame(pool.map(run_episode, jobs, chunksize=8))

    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    episodes.round(4).to_csv(output / "episodes.csv", index=False)
    summary = summarize(episodes)
    summary.to_csv(output / "summary.csv", index=False)
    print(f"{len(episodes)} bolum -> {output}")


if __name__ == "__main__":
    main()

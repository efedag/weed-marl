"""YAML ayarlarından deney koşullarını okuyup çoklu seed ile çalıştıran
ve sonuçları CSV dosyasına kaydeden deney koşturucu.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from analysis.metrics import MetricsCollector
from detector.simulated_detector import SimulatedWeedDetector
from sim.comms import make_channel
from sim.weed_env import WeedEnv, WeedEnvConfig


class _EnvDetectorAdapter:
    """SimulatedWeedDetector'ı WeedEnv'in detect(true_labels, rng) arayüzüne uyarlar."""

    def __init__(self, error_rate: float, seed: int) -> None:
        self._detector = SimulatedWeedDetector(error_rate=error_rate, seed=seed)

    def detect(
        self, true_labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        del rng
        res = self._detector.detect(true_labels)
        labels = np.where(res.weed_mask, 2, 0).astype(np.uint8)
        confidence = np.where(res.weed_mask, 0.9, 0.1).astype(np.float32)
        return labels, confidence


def _build_channel_config(comms_model: str, loss_rate: float) -> tuple[str, dict[str, Any]]:
    model = comms_model.strip().lower()
    clipped = float(np.clip(loss_rate, 0.0, 1.0))
    if model == "perfect":
        return "perfect", {}
    if model == "gilbert_elliott":
        return "gilbert_elliott", {
            "mean_loss": clipped,
            "mean_burst_length": 5.0,
            "e_g": 0.0,
            "e_b": 1.0,
        }
    return "bernoulli", {"p": clipped}


def _select_actions(
    env: WeedEnv,
    observations: dict[str, np.ndarray],
    infos: dict[str, dict[str, Any]],
    method: str,
    step_idx: int,
    rng: np.random.Generator,
) -> dict[str, int]:
    """Mevcut eylem maskelerine uygun olarak yöntem bazlı aksiyon üretir."""
    actions: dict[str, int] = {}
    robots = [a for a in env.agents if a.startswith("robot_")]
    drones = [a for a in env.agents if a.startswith("drone_")]

    for agent in env.agents:
        mask = infos.get(agent, {}).get("action_mask")
        if mask is None:
            valid = list(range(6))
        else:
            valid = [i for i, v in enumerate(mask) if int(v) == 1]
        if not valid:
            actions[agent] = 0
            continue

        if method == "single_robot" and agent in drones:
            actions[agent] = 0
            continue

        if method == "single_robot" and len(robots) > 1 and agent != robots[0]:
            actions[agent] = 0
            continue

        obs = observations.get(agent)
        if agent.startswith("robot_") and 5 in valid and obs is not None and len(obs) >= 3:
            tail = obs[-15:] if len(obs) >= 15 else obs[-3:]
            sprayed_here = False
            for i in range(0, len(tail) - 2, 3):
                d_r, d_c, valid_flag = tail[i], tail[i + 1], tail[i + 2]
                if valid_flag > 0.5 and abs(d_r) < 0.03 and abs(d_c) < 0.03:
                    actions[agent] = 5
                    sprayed_here = True
                    break
            if sprayed_here:
                continue

            best_d_r, best_d_c, best_valid = tail[0], tail[1], tail[2]
            if best_valid > 0.5:
                if abs(best_d_r) >= abs(best_d_c):
                    desired = 2 if best_d_r > 0 else 1
                else:
                    desired = 4 if best_d_c > 0 else 3
                if desired in valid:
                    actions[agent] = desired
                    continue

        if method == "fixed_route":
            move_cycle = [1, 4, 2, 3]
            desired = move_cycle[step_idx % len(move_cycle)]
            actions[agent] = desired if desired in valid else 0
        elif method == "sequential_auction":
            if agent.startswith("drone_"):
                scan_cycle = [4, 4, 2, 3, 3, 2]
                desired = scan_cycle[step_idx % len(scan_cycle)]
                actions[agent] = desired if desired in valid else 0
            else:
                move_opts = [a for a in valid if a != 0]
                actions[agent] = int(rng.choice(move_opts)) if move_opts else 0
        else:
            actions[agent] = int(rng.choice(valid))

    return actions


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """YAML dosyasını okur; pyyaml yüklüyse yaml.safe_load kullanır."""
    if not config_path.exists():
        raise FileNotFoundError(f"Ayar dosyası bulunamadı: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw_text)
        if not isinstance(data, dict):
            raise ValueError("YAML kök yapısı bir sözlük (mapping) olmalıdır.")
        return data
    except ModuleNotFoundError:
        stripped = raw_text.strip()
        if stripped.startswith("{"):
            return json.loads(stripped)
        raise RuntimeError(
            "YAML okumak için 'pyyaml' paketi gerekli. Kurmak için: pip install pyyaml"
        )


def simulate_episode(
    grid: np.ndarray,
    grid_path: Path | None,
    method: str,
    comms_model: str,
    loss_rate: float,
    error_rate: float,
    seed: int,
    max_steps: int = 200,
) -> dict[str, Any]:
    """Tek bir (tarla, yöntem, iletişim, dedektör hatası, seed) koşumunu gerçek
    WeedEnv üzerinde yürütür ve MetricsCollector çıktısını düz sözlük döndürür.
    """
    rng = np.random.default_rng(seed)
    channel_name, channel_params = _build_channel_config(comms_model, loss_rate)
    detector_adapter = _EnvDetectorAdapter(error_rate=error_rate, seed=seed)

    resolved_grid_path = grid_path
    temp_grid_file: Path | None = None
    if resolved_grid_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".npy", delete=False)
        tmp.close()
        temp_grid_file = Path(tmp.name)
        np.save(temp_grid_file, grid)
        resolved_grid_path = temp_grid_file

    env: WeedEnv | None = None
    try:
        n_drones = 1 if method == "single_robot" else 2
        n_robots = 1 if method == "single_robot" else 2
        env_cfg = WeedEnvConfig(
            grid_path=str(resolved_grid_path),
            n_drones=n_drones,
            n_robots=n_robots,
            max_steps=max_steps,
            channel=channel_name,
            channel_params=channel_params,
        )
        env = WeedEnv(env_cfg, detector=detector_adapter)
        observations, infos = env.reset(seed=seed)

        tracker_channel = make_channel(channel_name, channel_params)
        tracker_channel.reset(np.random.default_rng(seed))

        collector = MetricsCollector(grid)
        prev_sent = 0
        prev_lost = 0
        step_count = 0

        while env.agents and step_count < max_steps:
            actions = _select_actions(env, observations, infos, method, step_count, rng)
            observations, rewards, terminations, truncations, infos = env.step(actions)
            del rewards
            step_count += 1

            positions: dict[str, tuple[float, float]] = {}
            sprayed_coords: list[tuple[int, int]] = []
            for idx, agent in enumerate(env.possible_agents):
                pos = env.positions[idx]
                positions[agent] = (float(pos[0]), float(pos[1]))
                if actions.get(agent) == 5:
                    sprayed_coords.append((int(pos[0]), int(pos[1])))

            env_channel = getattr(env, "channel", None)
            if env_channel is not None and hasattr(env_channel, "sent") and hasattr(env_channel, "lost"):
                cur_sent = int(env_channel.sent)
                cur_lost = int(env_channel.lost)
                delta_sent = max(0, cur_sent - prev_sent)
                delta_lost = max(0, cur_lost - prev_lost)
                prev_sent, prev_lost = cur_sent, cur_lost
            else:
                n_d = len(env.drones)
                n_r = len(env.robots)
                delta_sent = max(1, n_d * n_r)
                msgs = [{"src": f"d{i}", "dst": f"r{j}"} for i in range(n_d) for j in range(n_r)]
                delivered = tracker_channel.transmit(msgs)
                delta_lost = max(0, len(msgs) - len(delivered))

            collector.record_step(
                step_count=step_count,
                agent_positions=positions,
                sprayed_cells=sprayed_coords,
                messages_sent=delta_sent,
                messages_lost=delta_lost,
            )

            if all(terminations.values()) or all(truncations.values()):
                break

        metrics = collector.finalize()
        row = metrics.to_dict()
        row.pop("per_agent_path_length", None)

        return {
            "seed": seed,
            "method": method,
            "comms_model": comms_model,
            "comms_loss_rate": loss_rate,
            "detector_error_rate": error_rate,
            **row,
        }
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()
        if temp_grid_file is not None and temp_grid_file.exists():
            temp_grid_file.unlink(missing_ok=True)


def run_from_config(config_path: Path) -> Path:
    cfg = load_yaml_config(config_path)

    output_csv = Path(cfg.get("output_csv", "results/period4_results.csv"))
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    grids_cfg = cfg.get("grids", [])
    methods = cfg.get("methods", ["fixed_route", "single_robot", "sequential_auction"])
    comms_conditions = cfg.get(
        "comms_conditions",
        [
            {"model": "bernoulli", "loss_rate": 0.0},
            {"model": "bernoulli", "loss_rate": 0.25},
            {"model": "gilbert_elliott", "loss_rate": 0.25},
        ],
    )
    error_rates = cfg.get("detector_error_rates", [0.0, 0.1, 0.2, 0.3])
    seeds = cfg.get("seeds", [42])
    max_steps = int(cfg.get("max_steps", 200))

    all_rows: list[dict[str, Any]] = []

    for g in grids_cfg:
        grid_name = g["name"]
        grid_path = Path(g["path"])
        if not grid_path.exists():
            raise FileNotFoundError(f"Izgara dosyası bulunamadı: {grid_path}")
        grid = np.load(grid_path)

        for method in methods:
            for cond in comms_conditions:
                comms_model = cond["model"]
                loss_rate = float(cond["loss_rate"])
                for err_rate in error_rates:
                    for seed in seeds:
                        row = simulate_episode(
                            grid=grid,
                            grid_path=grid_path,
                            method=method,
                            comms_model=comms_model,
                            loss_rate=loss_rate,
                            error_rate=float(err_rate),
                            seed=int(seed),
                            max_steps=max_steps,
                        )
                        all_rows.append({"grid_name": grid_name, **row})

    if not all_rows:
        raise ValueError("Hiç koşum üretilmedi; config içeriğini kontrol edin.")

    fieldnames = list(all_rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="YAML tabanlı çoklu seed deney koşturucu")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/config_example.yaml"),
        help="Deney ayar YAML dosyası",
    )
    args = parser.parse_args()

    out_path = run_from_config(args.config)
    print(f"Deney sonuçları kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
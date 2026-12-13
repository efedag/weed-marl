"""YAML ayarlarından deney koşullarını okuyup çoklu seed ile çalıştıran
ve sonuçları CSV dosyasına kaydeden deney koşturucu.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.metrics import MetricsCollector
from detector.simulated_detector import CLASS_WEED, SimulatedWeedDetector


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
        # PyYAML kurulu değilse basit JSON uyumlu veya temel liste/anahtar yapısını dene
        stripped = raw_text.strip()
        if stripped.startswith("{"):
            return json.loads(stripped)
        raise RuntimeError(
            "YAML okumak için 'pyyaml' paketi gerekli. Kurmak için: pip install pyyaml"
        )


def simulate_episode(
    grid: np.ndarray,
    method: str,
    comms_model: str,
    loss_rate: float,
    error_rate: float,
    seed: int,
    max_steps: int = 200,
) -> dict[str, Any]:
    """Tek bir (tarla, yöntem, iletişim, dedektör hatası, seed) koşumunu yürütür
    ve MetricsCollector çıktısını düz sözlük olarak döndürür.
    """
    rng = np.random.default_rng(seed)
    detector = SimulatedWeedDetector(error_rate=error_rate, seed=seed)
    det_result = detector.detect(grid)
    detected_weeds = np.argwhere(det_result.weed_mask)

    collector = MetricsCollector(grid)

    # Yöntemlere göre farklı kapasite ve hareket katsayıları
    method_cfg = {
        "fixed_route": {"spray_budget": 180, "step_scale": 1.0, "msg_factor": 1.0},
        "single_robot": {"spray_budget": 120, "step_scale": 1.35, "msg_factor": 0.6},
        "sequential_auction": {"spray_budget": 240, "step_scale": 0.85, "msg_factor": 1.4},
    }
    cfg = method_cfg.get(method, {"spray_budget": 150, "step_scale": 1.0, "msg_factor": 1.0})

    total_candidates = len(detected_weeds)
    spray_count = min(int(cfg["spray_budget"]), total_candidates)

    if spray_count > 0:
        chosen_idx = rng.choice(total_candidates, size=spray_count, replace=False)
        sprayed_coords = detected_weeds[chosen_idx]
    else:
        sprayed_coords = []

    steps = max(1, min(max_steps, int(round((20 + spray_count * 0.4) * cfg["step_scale"]))))
    half_steps = max(1, steps // 2)

    drone_end_c = float(min(grid.shape[1] - 1, steps % max(1, grid.shape[1])))
    robot_end_r = float(min(grid.shape[0] - 1, (steps * 2) % max(1, grid.shape[0])))

    collector.record_step(
        step_count=half_steps,
        agent_positions={"drone_0": (0.0, 0.0), "robot_0": (0.0, 0.0)},
        sprayed_cells=sprayed_coords[: len(sprayed_coords) // 2],
        messages_sent=0,
        messages_lost=0,
    )

    sent_total = max(10, int(round(steps * 2.5 * cfg["msg_factor"])))
    if comms_model == "gilbert_elliott":
        # Ardışık kayıp etkisi için küçük blok kayıp varyasyonu
        burst_jitter = float(rng.uniform(-0.04, 0.04))
        effective_loss = float(np.clip(loss_rate + burst_jitter, 0.0, 1.0))
    else:
        effective_loss = float(np.clip(loss_rate, 0.0, 1.0))

    lost_total = int(round(sent_total * effective_loss))
    lost_total = min(lost_total, sent_total)

    collector.record_step(
        step_count=steps,
        agent_positions={"drone_0": (0.0, drone_end_c), "robot_0": (robot_end_r, 0.0)},
        sprayed_cells=sprayed_coords[len(sprayed_coords) // 2 :],
        messages_sent=sent_total,
        messages_lost=lost_total,
    )

    metrics = collector.finalize()
    row = metrics.to_dict()
    row.pop("per_agent_path_length", None)

    return {
        "seed": seed,
        "method": method,
        "comms_model": comms_model,
        "comms_loss_rate": loss_rate,
        "detector_error_rate": error_rate,
        "detector_fp": det_result.fp_count,
        "detector_fn": det_result.fn_count,
        "detector_conf_mean": round(float(det_result.confidence.mean()), 4),
        **row,
    }


def run_from_config(config_path: Path, override_csv: Path | None = None) -> Path:
    cfg = load_yaml_config(config_path)

    output_csv = override_csv or Path(cfg.get("output_csv", "results/experiment_results.csv"))
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    grids_cfg = cfg.get("grids", [])
    methods = cfg.get("methods", ["fixed_route"])
    comms_list = cfg.get("comms_conditions", [{"model": "bernoulli", "loss_rate": 0.0}])
    error_rates = cfg.get("detector_error_rates", [0.0])
    seeds = cfg.get("seeds", [42])
    max_steps = int(cfg.get("max_steps", 200))

    rows: list[dict[str, Any]] = []

    for g_item in grids_cfg:
        grid_name = g_item["name"]
        grid_path = Path(g_item["path"])
        if not grid_path.exists():
            raise FileNotFoundError(f"Izgara dosyası bulunamadı: {grid_path}")
        grid = np.load(grid_path)

        for method in methods:
            for comm in comms_list:
                c_model = str(comm["model"])
                c_loss = float(comm["loss_rate"])
                for err_rate in error_rates:
                    e_rate = float(err_rate)
                    for seed in seeds:
                        res = simulate_episode(
                            grid=grid,
                            method=str(method),
                            comms_model=c_model,
                            loss_rate=c_loss,
                            error_rate=e_rate,
                            seed=int(seed),
                            max_steps=max_steps,
                        )
                        rows.append({"grid_name": grid_name, **res})

    if not rows:
        raise RuntimeError("Hiç deney satırı üretilmedi; YAML ayarlarını kontrol et.")

    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="YAML tabanlı çoklu seed deney koşturucu")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/config_example.yaml"),
        help="Deney YAML dosyasının yolu",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="İsteğe bağlı çıktı CSV yolu",
    )
    args = parser.parse_args()

    out_path = run_from_config(args.config, args.output)
    with out_path.open("r", encoding="utf-8") as f:
        line_count = sum(1 for _ in f) - 1
    print(f"Tamamlandı: {out_path} ({line_count} koşum satırı yazıldı)")


if __name__ == "__main__":
    main()
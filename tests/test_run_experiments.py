"""experiments.run_experiments ve analysis.summarize_results modülleri için birim testleri."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from analysis.summarize_results import summarize_by_detector_error, summarize_csv
from experiments.run_experiments import run_from_config


def _create_dummy_grid(path: Path, size: int = 8, weed_cells: int = 10) -> None:
    """Test için küçük bir ızgara (.npy) dosyası üretir."""
    grid = np.zeros((size, size), dtype=np.int64)
    flat = grid.ravel()
    flat[:weed_cells] = 2
    np.save(path, flat.reshape((size, size)))


def test_run_from_config_produces_expected_csv_rows(tmp_path: Path) -> None:
    grid_a = tmp_path / "grid_a.npy"
    grid_b = tmp_path / "grid_b.npy"
    _create_dummy_grid(grid_a, size=8, weed_cells=12)
    _create_dummy_grid(grid_b, size=8, weed_cells=8)

    out_csv = tmp_path / "out_results.csv"
    cfg_path = tmp_path / "test_config.yaml"

    cfg_content = f"""
{{
  "output_csv": "{out_csv.as_posix()}",
  "grids": [
    {{"name": "grid_a", "path": "{grid_a.as_posix()}"}},
    {{"name": "grid_b", "path": "{grid_b.as_posix()}"}}
  ],
  "methods": ["fixed_route", "sequential_auction"],
  "comms_conditions": [
    {{"model": "bernoulli", "loss_rate": 0.0}},
    {{"model": "gilbert_elliott", "loss_rate": 0.25}}
  ],
  "detector_error_rates": [0.0, 0.1],
  "seeds": [42, 101],
  "max_steps": 15
}}
"""
    cfg_path.write_text(cfg_content, encoding="utf-8")

    result_path = run_from_config(cfg_path)
    assert result_path.exists()

    with result_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 32
    required_cols = {
        "grid_name",
        "seed",
        "method",
        "comms_model",
        "comms_loss_rate",
        "detector_error_rate",
        "completion_steps",
        "sprayed_weed_rate_pct",
        "sprayed_area_rate_pct",
        "total_path_length",
        "messages_sent",
        "messages_lost",
        "message_loss_rate_pct",
    }
    assert required_cols.issubset(set(rows[0].keys()))


def test_summarize_csv_and_detector_breakdown(tmp_path: Path) -> None:
    grid_path = tmp_path / "grid_test.npy"
    _create_dummy_grid(grid_path, size=8, weed_cells=10)

    raw_csv = tmp_path / "raw.csv"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"""
{{
  "output_csv": "{raw_csv.as_posix()}",
  "grids": [{{"name": "grid_test", "path": "{grid_path.as_posix()}"}}],
  "methods": ["fixed_route", "single_robot"],
  "comms_conditions": [{{"model": "bernoulli", "loss_rate": 0.0}}],
  "detector_error_rates": [0.0, 0.2],
  "seeds": [42, 101],
  "max_steps": 15
}}
""",
        encoding="utf-8",
    )
    run_from_config(cfg_path)

    summary_csv = tmp_path / "summary.csv"
    summary_rows = summarize_csv(raw_csv, summary_csv)
    assert summary_csv.exists()
    assert len(summary_rows) == 2
    assert {r["Yontem"] for r in summary_rows} == {"fixed_route", "single_robot"}
    assert all(r["Kosum_Sayisi"] == "4" for r in summary_rows)

    det_csv = tmp_path / "det_summary.csv"
    det_rows = summarize_by_detector_error(raw_csv, det_csv)
    assert det_csv.exists()
    assert len(det_rows) == 4
    assert all("Dedektor_Hatasi" in r for r in det_rows)
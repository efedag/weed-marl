import numpy as np
import pytest

from detector.simulated_detector import (
    CLASS_CROP,
    CLASS_SOIL,
    CLASS_WEED,
    SimulatedWeedDetector,
)


def make_sample_grid(size: int = 64) -> np.ndarray:
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[:, : size // 2] = CLASS_CROP
    grid[: size // 4, : size // 4] = CLASS_WEED
    return grid


@pytest.mark.parametrize("rate", [0.0, 0.10, 0.20, 0.30])
def test_detector_error_rates_and_confidence_bounds(rate: float) -> None:
    grid = make_sample_grid(64)
    detector = SimulatedWeedDetector(error_rate=rate, seed=123)
    result = detector.detect(grid)

    assert result.predicted_grid.shape == (64, 64)
    assert result.predicted_grid.dtype == np.uint8
    assert result.confidence.shape == (64, 64)
    assert np.all((result.confidence >= 0.0) & (result.confidence <= 1.0))

    total_errors = result.fp_count + result.fn_count
    expected_errors = int(round(grid.size * rate))
    assert total_errors == expected_errors


def test_detector_seed_reproducibility() -> None:
    grid = np.load("data/grids_64/parcel_000_first000_gt_64x64.npy")
    d1 = SimulatedWeedDetector(error_rate=0.20, seed=42)
    d2 = SimulatedWeedDetector(error_rate=0.20, seed=42)

    r1 = d1.detect(grid)
    r2 = d2.detect(grid)

    assert np.array_equal(r1.predicted_grid, r2.predicted_grid)
    assert np.allclose(r1.confidence, r2.confidence)
    assert r1.fp_count == r2.fp_count
    assert r1.fn_count == r2.fn_count


def test_detector_invalid_inputs() -> None:
    detector = SimulatedWeedDetector(error_rate=0.1, seed=7)
    with pytest.raises(ValueError):
        detector.set_error_rate(1.5)

    bad_grid = np.array([[0, 9]], dtype=np.uint8)
    with pytest.raises(ValueError):
        detector.detect(bad_grid)

    with pytest.raises(ValueError):
        detector.detect(np.zeros((4, 4, 1), dtype=np.uint8))


def test_detector_call_interface() -> None:
    grid = make_sample_grid(16)
    detector = SimulatedWeedDetector(error_rate=0.10, seed=99)
    pred, conf = detector(grid)
    assert pred.shape == (16, 16)
    assert conf.shape == (16, 16)
    assert np.array_equal(pred == CLASS_WEED, pred == 2)
    assert np.any(pred != CLASS_SOIL)
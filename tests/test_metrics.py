import numpy as np
import pytest

from analysis.metrics import MetricsCollector, compute_path_length


def test_compute_path_length() -> None:
    assert compute_path_length([]) == 0.0
    assert compute_path_length([(0, 0)]) == 0.0
    assert compute_path_length([(0, 0), (3, 4)]) == pytest.approx(5.0)
    assert compute_path_length([(0, 0), (0, 2), (2, 2)]) == pytest.approx(4.0)


def test_metrics_collector_full_episode() -> None:
    grid = np.zeros((10, 10), dtype=np.uint8)
    # 10 adet yabancı ot hücresi (sınıf 2)
    weed_coords = [(0, i) for i in range(10)]
    for r, c in weed_coords:
        grid[r, c] = 2

    collector = MetricsCollector(grid)
    collector.record_step(
        step_count=1,
        agent_positions={"drone_0": (0, 0), "robot_0": (0, 0)},
        sprayed_cells=weed_coords[:5],  # 5 doğru ot ilaçlandı
        messages_sent=20,
        messages_lost=4,
    )
    collector.record_step(
        step_count=2,
        agent_positions={"drone_0": (0, 3), "robot_0": (4, 0)},
        sprayed_cells=[(5, 5)],  # 1 gereksiz hücre (toprak) ilaçlandı
        messages_sent=30,
        messages_lost=6,
    )

    metrics = collector.finalize()
    assert metrics.completion_steps == 2
    assert metrics.true_positive_sprays == 5
    assert metrics.false_positive_sprays == 1
    assert metrics.sprayed_weed_rate_pct == pytest.approx(50.0)
    assert metrics.sprayed_area_rate_pct == pytest.approx(6.0)  # 6 / 100 hücre
    assert metrics.total_path_length == pytest.approx(7.0)  # 3.0 + 4.0
    assert metrics.messages_sent == 50
    assert metrics.messages_lost == 10
    assert metrics.messages_delivered == 40
    assert metrics.message_loss_rate_pct == pytest.approx(20.0)


def test_metrics_collector_invalid_messages() -> None:
    grid = np.zeros((4, 4), dtype=np.uint8)
    collector = MetricsCollector(grid)
    with pytest.raises(ValueError):
        collector.finalize(messages_sent=10, messages_lost=15)
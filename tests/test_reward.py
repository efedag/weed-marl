
"""Unit tests for the weed-control reward function."""

import pytest

from marl.reward import RewardConfig, calculate_reward


def test_successful_spray():
    assert calculate_reward(weeds_sprayed=1) == pytest.approx(9.9)


def test_unnecessary_spray():
    assert calculate_reward(unnecessary_sprays=1) == pytest.approx(-5.1)


def test_step_penalty():
    assert calculate_reward() == pytest.approx(-0.1)


def test_multiple_weeds():
    assert calculate_reward(weeds_sprayed=2) == pytest.approx(19.9)


def test_combined_events():
    assert calculate_reward(
        weeds_sprayed=2,
        unnecessary_sprays=1,
    ) == pytest.approx(14.9)


def test_negative_counts_rejected():
    with pytest.raises(ValueError):
        calculate_reward(weeds_sprayed=-1)


def test_custom_reward_config():
    config = RewardConfig(
        weed_sprayed_reward=5.0,
        unnecessary_spray_penalty=-2.0,
        step_penalty=-0.5,
    )

    assert calculate_reward(
        weeds_sprayed=1,
        config=config,
    ) == pytest.approx(4.5)


def test_exploration_reward():
    config = RewardConfig(exploration_reward=0.02)

    assert calculate_reward(
        config=config,
        new_explored_cells=10,
    ) == pytest.approx(0.1)


def test_discovery_reward():
    config = RewardConfig(discovery_reward=0.5)

    assert calculate_reward(
        config=config,
        new_discovered_weeds=3,
    ) == pytest.approx(1.4)


def test_approach_reward():
    config = RewardConfig(approach_reward=0.2)

    assert calculate_reward(
        config=config,
        approach_progress=2,
    ) == pytest.approx(0.3)


def test_moving_away_penalty():
    config = RewardConfig(approach_reward=0.2)

    assert calculate_reward(
        config=config,
        approach_progress=-2,
    ) == pytest.approx(-0.5)


def test_shaping_disabled_by_default():
    assert calculate_reward(
        new_explored_cells=100,
        new_discovered_weeds=20,
        approach_progress=10,
    ) == pytest.approx(-0.1)


def test_combined_shaping_reward():
    config = RewardConfig(
        weed_sprayed_reward=20,
        unnecessary_spray_penalty=-2,
        exploration_reward=0.02,
        discovery_reward=0.5,
        approach_reward=0.2,
    )

    assert calculate_reward(
        weeds_sprayed=1,
        unnecessary_sprays=1,
        config=config,
        new_explored_cells=10,
        new_discovered_weeds=2,
        approach_progress=2,
    ) == pytest.approx(19.5)

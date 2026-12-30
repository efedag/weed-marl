import numpy as np
import pytest

from marl.reward import RewardConfig
from sim.weed_env import WeedEnv, WeedEnvConfig, STAY, RIGHT


def make_env(enabled=True):
    return WeedEnv(
        WeedEnvConfig(
            grid_size=32,
            max_steps=200,
            channel="perfect",
            reward=RewardConfig(
                exploration_reward=0.02 if enabled else 0.0,
                discovery_reward=0.5 if enabled else 0.0,
            ),
        )
    )


def stay_actions(env):
    return {a: STAY for a in env.agents}


def test_no_reward_for_repeated_discovery():
    env = make_env()
    env.reset(seed=42)

    for _ in range(5):
        _, rewards, _, _, _ = env.step(stay_actions(env))

        assert all(
            r == pytest.approx(-0.1)
            for r in rewards.values()
        )

    env.close()


def test_new_exploration_reward():
    env = make_env()
    env.reset(seed=42)

    before_cells = env.drone_explored.any(axis=0).copy()
    before_weeds = env.robot_known_weed.any(axis=0).copy()

    actions = stay_actions(env)
    actions[env.drones[0]] = RIGHT

    _, rewards, _, _, _ = env.step(actions)

    new_cells = int(
        (env.drone_explored.any(axis=0) & ~before_cells).sum()
    )

    new_weeds = int(
        (env.robot_known_weed.any(axis=0) & ~before_weeds).sum()
    )

    assert new_cells > 0

    expected = -0.1 + new_cells * 0.02 + new_weeds * 0.5

    assert all(
        r == pytest.approx(expected)
        for r in rewards.values()
    )

    env.close()


def test_reward_history_resets():
    env = make_env()
    results = []

    for _ in range(2):
        env.reset(seed=42)

        actions = stay_actions(env)
        actions[env.drones[0]] = RIGHT

        _, rewards, _, _, _ = env.step(actions)
        results.append(next(iter(rewards.values())))

    assert results[0] > -0.1
    assert results[0] == pytest.approx(results[1])

    env.close()


def test_disabled_shaping_preserves_reward():
    env = make_env(enabled=False)
    env.reset(seed=42)

    actions = stay_actions(env)
    actions[env.drones[0]] = RIGHT

    _, rewards, _, _, _ = env.step(actions)

    assert all(
        r == pytest.approx(-0.1)
        for r in rewards.values()
    )

    env.close()

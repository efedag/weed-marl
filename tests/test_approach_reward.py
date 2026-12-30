import pytest

from marl.reward import RewardConfig
from sim.weed_env import WeedEnv, WeedEnvConfig
from sim.weed_env import STAY, RIGHT, LEFT


def make_env(coefficient=0.2, known=True):
    env = WeedEnv(
        WeedEnvConfig(
            grid_size=32,
            max_steps=200,
            channel="perfect",
            reward=RewardConfig(
                approach_reward=coefficient,
                exploration_reward=0.0,
                discovery_reward=0.0,
            ),
        )
    )

    env.reset(seed=42)

    a = env.config.n_drones

    env.positions[a] = [10, 10]
    env.robot_known_weed[:] = False
    env.seen_sprayed[:] = False

    if known:
        env.robot_known_weed[0, 10, 15] = True

    # Sabit hedefle hareket odakli test.
    env._sense_and_communicate = lambda: None

    return env


def move_robot(env, action):
    actions = {a: STAY for a in env.agents}
    robot = env.possible_agents[env.config.n_drones]
    actions[robot] = action

    _, rewards, _, _, _ = env.step(actions)

    reward = next(iter(rewards.values()))

    assert all(
        r == pytest.approx(reward)
        for r in rewards.values()
    )

    return reward


def test_moving_toward_target():
    env = make_env()
    assert move_robot(env, RIGHT) == pytest.approx(0.1)
    env.close()


def test_moving_away_from_target():
    env = make_env()
    assert move_robot(env, LEFT) == pytest.approx(-0.3)
    env.close()


def test_staying_still():
    env = make_env()
    assert move_robot(env, STAY) == pytest.approx(-0.1)
    env.close()


def test_no_known_target():
    env = make_env(known=False)
    assert move_robot(env, RIGHT) == pytest.approx(-0.1)
    env.close()


def test_back_and_forth():
    env = make_env()

    forward = move_robot(env, RIGHT)
    backward = move_robot(env, LEFT)

    assert forward + backward == pytest.approx(-0.2)

    env.close()


def test_disabled_approach_reward():
    env = make_env(coefficient=0.0)
    assert move_robot(env, RIGHT) == pytest.approx(-0.1)
    env.close()


def test_ignore_already_sprayed_target():
    env = make_env()

    a = env.config.n_drones
    env.seen_sprayed[a, 10, 15] = True

    assert move_robot(env, RIGHT) == pytest.approx(-0.1)

    env.close()

import numpy as np
import pytest

from marl.epymarl_wrapper import WeedMARLWrapper


@pytest.fixture
def env():
    wrapper = WeedMARLWrapper(
        seed=42,
        grid_size=16,
        n_drones=2,
        n_robots=2,
        max_steps=200,
    )
    wrapper.reset()
    yield wrapper
    wrapper.close()


def test_environment_info(env):
    info = env.get_env_info()

    assert info["n_agents"] == 4
    assert info["n_actions"] == 6
    assert info["obs_shape"] == 121
    assert info["state_shape"] == 781
    assert info["episode_limit"] == 200


def test_observation_shape(env):
    assert np.asarray(env.get_obs()).shape == (4, 121)

    for i in range(4):
        assert np.asarray(
            env.get_obs_agent(i)
        ).shape == (121,)


def test_global_state_shape(env):
    assert env.get_state().shape == (781,)


def test_action_masks(env):
    masks = np.asarray(env.get_avail_actions())

    assert masks.shape == (4, 6)
    assert np.all(masks[:2, 5] == 0)
    assert np.all(masks[2:, 5] == 1)
    assert np.all(masks[:, 0] == 1)


def test_team_reward_not_duplicated(env):
    _, reward, _, _, _ = env.step(
        [0, 0, 0, 0]
    )

    assert np.isclose(reward, -0.1)


def test_invalid_action_count(env):
    with pytest.raises(ValueError):
        env.step([0, 0])


def test_seed_reproducibility(env):
    env.reset(seed=42)

    obs1 = np.asarray(env.get_obs()).copy()
    state1 = env.get_state().copy()

    env.reset(seed=42)

    np.testing.assert_array_equal(
        obs1, env.get_obs()
    )

    np.testing.assert_array_equal(
        state1, env.get_state()
    )


def test_truncation_and_final_state():
    env = WeedMARLWrapper(
        seed=42,
        grid_size=16,
        max_steps=1,
    )

    try:
        env.reset()

        obs, reward, terminated, truncated, info = (
            env.step([0, 0, 0, 0])
        )

        assert not terminated
        assert truncated
        assert info["episode_limit"]

        assert np.asarray(obs).shape == (4, 121)
        assert env.get_state().shape == (781,)
        assert np.asarray(
            env.get_avail_actions()
        ).shape == (4, 6)

        with pytest.raises(RuntimeError):
            env.step([0, 0, 0, 0])

        env.reset(seed=42)
        env.step([0, 0, 0, 0])

    finally:
        env.close()


def test_common_reward_required():
    with pytest.raises(ValueError):
        WeedMARLWrapper(common_reward=False)


def test_32x32_dimensions():
    env = WeedMARLWrapper(
        seed=42,
        grid_size=32,
    )

    try:
        env.reset()

        assert np.asarray(
            env.get_obs()
        ).shape == (4, 121)

        assert env.get_state().shape == (781,)

    finally:
        env.close()

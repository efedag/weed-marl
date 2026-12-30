"""EPyMARL adapter for the WeedEnv simulator."""

import numpy as np

from sim.weed_env import WeedEnv, WeedEnvConfig


class WeedMARLWrapper:

    def __init__(
        self,
        seed=None,
        common_reward=True,
        reward_scalarisation="sum",
        **env_args,
    ):
        if not common_reward:
            raise ValueError("WeedMARL requires common rewards.")

        env_args.pop("key", None)
        env_args.pop("map_name", None)

        self.env = WeedEnv(
            WeedEnvConfig.from_dict(env_args)
        )

        self.seed_value = seed
        self.agent_ids = tuple(self.env.possible_agents)
        self.n_agents = len(self.agent_ids)
        self.episode_limit = self.env.config.max_steps
        self._done = False

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed_value = seed

        _, infos = self.env.reset(
            seed=self.seed_value,
            options=options,
        )

        self.seed_value = None
        self._done = False

        return self.get_obs(), infos

    def step(self, actions):
        if self._done:
            raise RuntimeError("Reset required before step.")

        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()

        actions = np.asarray(actions).reshape(-1)

        if len(actions) != self.n_agents:
            raise ValueError("Incorrect number of actions.")

        action_dict = {
            agent: int(action)
            for agent, action in zip(
                self.agent_ids, actions
            )
        }

        _, rewards, terminations, truncations, infos = (
            self.env.step(action_dict)
        )

        reward = float(rewards[self.agent_ids[0]])

        terminated = all(terminations.values())
        truncated = all(truncations.values())

        self._done = terminated or truncated

        info = {
            "episode_limit": bool(
                truncated and not terminated
            )
        }

        episode = infos[self.agent_ids[0]].get(
            "episode", {}
        )

        for key, value in episode.items():
            if isinstance(
                value, (int, float, np.number)
            ):
                info[key] = float(value)

        return (
            self.get_obs(),
            reward,
            terminated,
            truncated,
            info,
        )

    def get_obs(self):
        return self.env.get_obs()

    def get_obs_agent(self, agent_id):
        return self.env.get_obs_agent(agent_id)

    def get_obs_size(self):
        return self.env.get_obs_size()

    def get_state(self):
        return self.env.get_state()

    def get_state_size(self):
        return self.env.get_state_size()

    def get_avail_actions(self):
        return self.env.get_avail_actions()

    def get_avail_agent_actions(self, agent_id):
        return self.env.get_avail_agent_actions(agent_id)

    def get_total_actions(self):
        return self.env.get_total_actions()

    def get_env_info(self):
        return self.env.get_env_info()

    def get_stats(self):
        return {}

    def seed(self, seed=None):
        self.seed_value = seed

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    def save_replay(self):
        pass

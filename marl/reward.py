"""Reward function for multi-agent weed control."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    weed_sprayed_reward: float = 10.0
    unnecessary_spray_penalty: float = -5.0
    step_penalty: float = -0.1

    exploration_reward: float = 0.0
    discovery_reward: float = 0.0
    approach_reward: float = 0.0


def calculate_reward(
    weeds_sprayed: int = 0,
    unnecessary_sprays: int = 0,
    config: RewardConfig | None = None,
    new_explored_cells: int = 0,
    new_discovered_weeds: int = 0,
    approach_progress: float = 0.0,
) -> float:

    if min(
        weeds_sprayed,
        unnecessary_sprays,
        new_explored_cells,
        new_discovered_weeds,
    ) < 0:
        raise ValueError("Event counts cannot be negative.")

    if config is None:
        config = RewardConfig()

    return (
        weeds_sprayed * config.weed_sprayed_reward
        + unnecessary_sprays * config.unnecessary_spray_penalty
        + config.step_penalty
        + new_explored_cells * config.exploration_reward
        + new_discovered_weeds * config.discovery_reward
        + approach_progress * config.approach_reward
    )

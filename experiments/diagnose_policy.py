import numpy as np

from sim.weed_env import (
    WeedEnv,
    WeedEnvConfig,
    STAY,
    UP,
    DOWN,
    LEFT,
    RIGHT,
    SPRAY,
)


def heuristic_actions(env, rng):
    actions = {}
    masks = env.action_masks()

    for i, agent in enumerate(env.possible_agents):
        valid = np.flatnonzero(masks[i])

        if agent in env.drones:
            actions[agent] = int(rng.choice(valid))
            continue

        j = i - env.config.n_drones
        row, col = env.positions[i]

        known = (
            env.robot_known_weed[j]
            & ~env.seen_sprayed[i]
        )

        if known[row, col] and masks[i, SPRAY]:
            actions[agent] = SPRAY
            continue

        targets = np.argwhere(known)

        if len(targets) == 0:
            moves = valid[valid != SPRAY]
            actions[agent] = int(rng.choice(moves))
            continue

        distances = np.abs(
            targets - env.positions[i]
        ).sum(axis=1)

        target_row, target_col = targets[
            np.argmin(distances)
        ]

        candidates = []

        if target_row < row:
            candidates.append(UP)
        elif target_row > row:
            candidates.append(DOWN)

        if target_col < col:
            candidates.append(LEFT)
        elif target_col > col:
            candidates.append(RIGHT)

        candidates = [
            a for a in candidates if masks[i, a]
        ]

        actions[agent] = (
            int(rng.choice(candidates))
            if candidates else STAY
        )

    return actions


def run_episode(seed, policy):
    env = WeedEnv(
        WeedEnvConfig(
            grid_size=32,
            n_drones=2,
            n_robots=2,
            max_steps=200,
            channel="perfect",
        )
    )

    rng = np.random.default_rng(seed)
    env.reset(seed=seed)

    total_reward = 0.0

    while env.agents:
        if policy == "heuristic":
            actions = heuristic_actions(env, rng)
        else:
            masks = env.action_masks()

            actions = {
                a: int(rng.choice(np.flatnonzero(masks[i])))
                for i, a in enumerate(env.possible_agents)
            }

        _, rewards, _, _, infos = env.step(actions)

        total_reward += next(iter(rewards.values()))

    summary = next(iter(infos.values()))["episode"]

    result = [
        summary["weed_sprayed_ratio"] * 100,
        summary["sprayed_area_ratio"] * 100,
        summary["unnecessary_sprays"],
        total_reward,
    ]

    env.close()
    return result


for policy in ["random", "heuristic"]:
    results = []

    print(f"\nPOLICY: {policy.upper()}")

    for seed in range(42, 52):
        result = run_episode(seed, policy)
        results.append(result)

        print(
            f"Seed {seed}: "
            f"Weed={result[0]:.2f}% | "
            f"Area={result[1]:.2f}% | "
            f"Wrong={result[2]:.0f} | "
            f"Return={result[3]:.2f}"
        )

    mean = np.mean(results, axis=0)
    std = np.std(results, axis=0)

    print("\nAVERAGE RESULTS")
    print(f"Weed sprayed: {mean[0]:.2f}%")
    print(f"Weed ratio std: {std[0]:.2f}")
    print(f"Sprayed area: {mean[1]:.2f}%")
    print(f"Wrong sprays: {mean[2]:.2f}")
    print(f"Return: {mean[3]:.2f}")

# WEED-MARL — Period 4 Progress Report

**Author:** Pelin Konak
**Date:** December 30, 2026
**Period:** December 16, 2026 – January 3, 2027

## 1. Executive Summary

The WEED-MARL simulator was successfully integrated
with EPyMARL for MAPPO training.

Nine preliminary experiments were completed, including
16x16 and 32x32 environments, reward coefficient tuning,
reward shaping, and learning rate optimization.

The best preliminary 32x32 configuration was EXP07,
achieving a final weed sprayed ratio of 11.51%.

## 2. Completed Implementation

- EPyMARL-compatible environment wrapper.
- Centralized global state for the critic.
- Decentralized agent observations.
- Dynamic action masking.
- Shared team reward handling.
- Episode termination and truncation handling.
- Configurable reward shaping.
- Reproducible experiment configurations.
- Automated training and setup scripts.
- Learning curve visualization.
- Comparative experiment analysis.

## 3. Environment Configuration

| Parameter | Value |
|---|---|
| Training grid | 32x32 |
| Drones | 2 |
| Robots | 2 |
| Observation dimension | 121 |
| Global state dimension | 781 |
| Available actions | 6 |
| Episode limit | 200 |
| Communication | Perfect |
| Training seed | 42 |

## 4. Experiment Results

| Experiment | Grid | Final Weed Sprayed Ratio |
|---|---|---:|
| EXP01 | 16x16 | 0.00% |
| EXP02 | 32x32 | 0.00% |
| EXP03 | 32x32 | 0.00% |
| EXP04 | 32x32 | 0.00% |
| EXP05 | 32x32 | 0.10% |
| EXP06 | 32x32 | 1.14% |
| EXP07 | 32x32 | 11.51% |
| EXP08 | 32x32 | 2.49% |
| EXP09 | 32x32 | 6.54% |

Total research training environment steps: 808,400.

The 16x16 experiment was an integration experiment
and is excluded from direct 32x32 comparisons.

## 5. Reward Engineering

The initial reward function resulted in policies
that avoided spraying to minimize penalties.

Three additional reward components were introduced:

- Exploration reward for newly explored cells.
- Discovery reward for newly reported weeds.
- Approach reward for reducing the distance to
  known and unsprayed weed targets.

The approach reward uses communicated weed knowledge
rather than privileged ground-truth weed locations.

### Selected Preliminary Reward Configuration

| Reward Component | Coefficient |
|---|---:|
| Successful weed spraying | 20.0 |
| Unnecessary spraying | -2.0 |
| Step penalty | -0.1 |
| Exploration | 0.02 |
| Discovery | 0.5 |
| Approach | 0.2 |

Reward shaping remains optional and is disabled
by default to preserve baseline reward behavior.

## 6. Diagnostic Policy Evaluation

A heuristic diagnostic policy was evaluated using
10 seeds in the 32x32 environment.

| Metric | Random | Heuristic |
|---|---:|---:|
| Weed sprayed ratio | 3.66% | 26.50% |
| Unnecessary sprays | 39.70 | 0.00 |
| Episode return | -181.50 | 246.00 |

The heuristic uses the full robot knowledge map.
It is a diagnostic reference, not a directly
comparable decentralized MAPPO baseline.

## 7. Learning Rate Tuning

| Learning Rate | Final Weed Ratio | Test Return | Unnecessary Sprays | Critic Loss |
|---|---:|---:|---:|---:|
| 0.0001 | 2.49% | -4.82 | 27.70 | 1.71 |
| 0.0003 | 11.51% | 217.01 | 9.35 | 18.89 |
| 0.0005 | 6.54% | 46.13 | 37.95 | 8.39 |

Learning rate 0.0003 was selected provisionally
for subsequent experiments.

EXP07 improved from 5.075% to 11.5117% weed coverage,
an increase of approximately 6.44 percentage points.

Unnecessary sprays decreased from 44.50 to 9.35.

## 8. Testing and Validation

- Existing tests before integration: 88.
- Total tests after integration: 115.
- Passed: 115.
- Failed: 0.
- Clean environment installation: successful.
- Environment registration smoke test: successful.
- End-to-end 400-timestep training test: successful.

The short validation run is excluded from the
808,400 research training environment steps.

## 9. Reproducibility

Validated platform: macOS Apple Silicon (M4).

MAPPO training dependencies:

- Python 3.10.22
- PyTorch 2.14.1
- NumPy 2.2.6
- Gymnasium 1.4.0
- PettingZoo 1.27.0
- Sacred 0.8.7
- Setuptools 80.9.0

EPyMARL commit:

cbc38c09588064eab978501d0f12c2cf58fa7fc2

### Installation

From the repository root:

    bash scripts/setup_mappo.sh

### Training

    bash scripts/train_mappo.sh mappo_32x32_exp07 42 100000 0.0003

### Visualization

Using the project Python environment:

    python experiments/compare_mappo.py

## 10. Comparative Figures

![Final performance](../results/mappo/comparison/final_performance.png)

![Reward shaping](../results/mappo/comparison/reward_shaping_comparison.png)

![Learning rate tuning](../results/mappo/comparison/learning_rate_comparison.png)

![Critic loss](../results/mappo/comparison/comparison_critic_loss.png)

## 11. Limitations

- MAPPO experiments currently use a single training seed.
- Statistical significance has not been established.
- EXP07 critic loss increased during training.
- The final 90% weed spraying target has not been reached.
- Current experiments use perfect communication.
- Returns across different reward functions are not
  directly comparable.
- Approach reward may introduce oscillatory behavior
  under discounting or changing targets.
- Linux and Windows compatibility remain unverified.
- Upstream PyTorch indexing and Sacred deprecation
  warnings remain, but training completed successfully.

## 12. Next Period

January 4–17, 2027:

- Extend MAPPO training to 64x64 environments.
- Introduce communication loss and detector uncertainty.
- Investigate critic stability.
- Improve exploration and task completion.
- Evaluate generalization and robustness.
- Compare MAPPO against established baselines under
  identical evaluation conditions.

## 13. Conclusion

The Period 4 MAPPO integration and preliminary
optimization milestones have been achieved.

An increasing weed spraying learning curve was
observed in EXP07. Further multi-seed evaluation
and optimization are required before claiming
robust superiority over existing baselines.

#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

EPYMARL_DIR="${EPYMARL_DIR:-$ROOT/.external/epymarl}"

PYTHON_BIN="${MAPPO_PYTHON:-$ROOT/.venv-mappo/bin/python}"

CONFIG="${1:-mappo_32x32_exp07}"
SEED="${2:-42}"
TIMESTEPS="${3:-100000}"
LR="${4:-0.0003}"

export PYTHONPATH="$ROOT:$EPYMARL_DIR/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$EPYMARL_DIR"

"$PYTHON_BIN" src/main.py \
    --config=mappo \
    --env-config="$CONFIG" \
    with \
    seed="$SEED" \
    use_cuda=False \
    common_reward=True \
    reward_scalarisation=mean \
    batch_size_run=2 \
    batch_size=2 \
    buffer_size=10 \
    lr="$LR" \
    t_max="$TIMESTEPS" \
    test_nepisode=20 \
    test_interval=5000 \
    log_interval=5000 \
    runner_log_interval=5000 \
    learner_log_interval=5000 \
    save_model=True \
    save_model_interval=10000

#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

EPYMARL_DIR="${EPYMARL_DIR:-$ROOT/.external/epymarl}"
VENV="$ROOT/.venv-mappo"

EPYMARL_COMMIT="cbc38c09588064eab978501d0f12c2cf58fa7fc2"

PYTHON_BIN="${PYTHON_BIN:-python3.10}"

echo "=== WEED-MARL MAPPO Setup ==="

"$PYTHON_BIN" --version

"$PYTHON_BIN" -c \
'import sys; assert sys.version_info[:2] == (3, 10), "Python 3.10 required"'

mkdir -p "$(dirname "$EPYMARL_DIR")"

if [ ! -d "$EPYMARL_DIR/.git" ]; then
    git clone https://github.com/uoe-agents/epymarl.git \
        "$EPYMARL_DIR"
fi

CURRENT_COMMIT="$(git -C "$EPYMARL_DIR" rev-parse HEAD)"

if [ "$CURRENT_COMMIT" != "$EPYMARL_COMMIT" ]; then
    if [ -n "$(git -C "$EPYMARL_DIR" status --porcelain)" ]; then
        echo "EPyMARL has local changes. Aborting."
        exit 1
    fi

    git -C "$EPYMARL_DIR" fetch origin
    git -C "$EPYMARL_DIR" checkout --detach "$EPYMARL_COMMIT"
fi

if [ ! -d "$VENV" ]; then
    "$PYTHON_BIN" -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip

"$VENV/bin/python" -m pip install \
    -r "$ROOT/requirements-mappo.txt"

"$VENV/bin/python" -m pip check

"$VENV/bin/python" - "$EPYMARL_DIR" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1]) / "src/envs/__init__.py"

code = path.read_text()

# Make SMAClite an optional dependency.
code = code.replace(
    "from .smaclite_wrapper import SMACliteWrapper",
    "try:\n"
    "    from .smaclite_wrapper import SMACliteWrapper\n"
    "except ImportError:\n"
    "    SMACliteWrapper = None",
) if "SMACliteWrapper = None" not in code else code

code = code.replace(
    'REGISTRY["smaclite"] = smaclite_fn',
    'if SMACliteWrapper is not None:\n'
    '    REGISTRY["smaclite"] = smaclite_fn',
) if "if SMACliteWrapper is not None:" not in code else code

marker = "# WEED-MARL environment registration"

if marker not in code:
    code += """

# WEED-MARL environment registration
def weed_marl_fn(**kwargs):
    from marl.epymarl_wrapper import WeedMARLWrapper
    return WeedMARLWrapper(**kwargs)

REGISTRY["weed_marl"] = weed_marl_fn
"""
path.write_text(code)

print("WEED-MARL environment registered.")
PY

cp "$ROOT"/experiments/configs/mappo_*.yaml \
    "$EPYMARL_DIR/src/config/envs/"

export PYTHONPATH="$ROOT:$EPYMARL_DIR/src"

"$VENV/bin/python" - <<'PY'
from envs import REGISTRY

env = REGISTRY["weed_marl"](
    grid_size=16,
    seed=42,
    common_reward=True,
    reward_scalarisation="mean",
)

env.reset()

print("Environment info:", env.get_env_info())

env.close()

print("MAPPO smoke test passed.")
PY

echo "Setup completed successfully."

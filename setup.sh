#!/usr/bin/env bash
# One-shot environment setup for audio-eval.
#
# This script creates isolated uv virtual environments for each evaluation module.
# Run once after cloning the repository:
#
#   bash setup.sh
#
# Requirements:
#   - Python 3.10+
#   - uv  (https://github.com/astral-sh/uv)
#
# After setup, activate the relevant environment before running scripts:
#   source distribution_evals/.venv/bin/activate
#   source signal_evals/.venv/bin/activate

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Setting up distribution_evals environment ==="
cd "${REPO_ROOT}/distribution_evals"
uv sync
echo "distribution_evals: done"

echo ""
echo "=== Setting up signal_evals environment ==="
cd "${REPO_ROOT}/signal_evals"
uv sync
echo "signal_evals: done"

echo ""
echo "=== Setup complete ==="
echo ""
echo "Activate environments:"
echo "  Distribution: source distribution_evals/.venv/bin/activate"
echo "  Signal:       source signal_evals/.venv/bin/activate"
echo ""
echo "Optional: build ViSQOL for the signal_evals MOS-LQO metric:"
echo "  See signal_evals/VISQOL_SETUP.md"

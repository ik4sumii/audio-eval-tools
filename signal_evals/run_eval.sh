#!/usr/bin/env bash
# Signal-level evaluation: SI-SDR, Mel loss, STFT loss, waveform L1, and optionally ViSQOL.
#
# Usage:
#   cd signal_evals
#   uv sync
#   source .venv/bin/activate
#   bash run_eval.sh
#
# Arguments (edit below or override via argbind):
#   GT_AUDIO    - directory of ground-truth audio files
#   PRED_AUDIO  - directory of predicted/generated audio files (matched by filename)
#   SAVE_PATH   - directory to write signal_metrics_<sr>.csv
#   N_PROC      - number of parallel worker processes
#
# Optional:
#   TARGET_SR   - set to a sample rate (e.g. 44100 or 48000) to resample all files.
#                 Leave empty to use each GT file's native sample rate.
#   ENABLE_VISQOL - set to 1 to enable ViSQOL (requires a Bazel build; see VISQOL_SETUP.md)

set -euo pipefail

GT_AUDIO="/path/to/ground_truth_audio"
PRED_AUDIO="/path/to/generated_audio"
SAVE_PATH="${PRED_AUDIO}"
N_PROC=4
TARGET_SR=""           # leave empty to use GT native SR, or set e.g. 44100
ENABLE_VISQOL=0        # set to 1 to enable ViSQOL

# Build argbind args
EXTRA_ARGS=""
if [ -n "${TARGET_SR}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --target_sr=${TARGET_SR}"
fi
if [ "${ENABLE_VISQOL}" = "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --enable_visqol"
fi

uv run python signal_eval.py \
    --gt_audio "${GT_AUDIO}" \
    --pred_audio "${PRED_AUDIO}" \
    --save_path "${SAVE_PATH}" \
    --n_proc "${N_PROC}" \
    ${EXTRA_ARGS}

#!/usr/bin/env bash
# Distribution-based evaluation: FD, MMD, KAD, LPAPS across multiple embeddings.
#
# Usage:
#   cd distribution_evals
#   uv sync
#   source .venv/bin/activate
#   bash run_eval.sh
#
# Arguments (edit below):
#   GT_AUDIO        - directory of ground-truth audio files
#   PRED_AUDIO      - directory of predicted/generated audio files
#   CLAP_MODEL_PATH - path to LAION-CLAP checkpoint (.pt file)
#                     Required only when using CLAP or LPAPS features.
#                     Download: https://huggingface.co/lukewys/laion_clap/blob/main/music_audioset_epoch_15_esc_90.14.pt
#
# Embedding feature toggles (space-separated subset of: vggish passt openl3 clap lpaps mert):
#   FEATURES        - which embeddings to extract (default: all)
#
# Metric toggles (space-separated subset of: fd mmd kad lpaps, or exact keys like FD-VGGish):
#   METRICS         - which metrics to compute (default: all)
#
# Window settings:
#   WINDOW_LENGTH   - audio window length in seconds (default: 10.0)
#   HOP             - hop between windows in seconds (default: same as WINDOW_LENGTH)

set -euo pipefail

GT_AUDIO="/path/to/ground_truth_audio"
PRED_AUDIO="/path/to/generated_audio"
CLAP_MODEL_PATH="/path/to/music_audioset_epoch_15_esc_90.14.pt"

FEATURES="vggish passt openl3 clap lpaps mert"   # or e.g. "vggish passt" to skip CLAP/MERT
METRICS="fd mmd lpaps"                            # or "all" for every metric
WINDOW_LENGTH=10.0
HOP=""  # leave empty to use WINDOW_LENGTH (non-overlapping)

# Build optional args
EXTRA_ARGS=""
if [ -n "${HOP}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --hop ${HOP}"
fi

python distribution_eval.py \
    --gt_audio "${GT_AUDIO}" \
    --pred_audio "${PRED_AUDIO}" \
    --clap_model_path "${CLAP_MODEL_PATH}" \
    --window_length "${WINDOW_LENGTH}" \
    --features ${FEATURES} \
    --metrics ${METRICS} \
    --recompute_pred_cache \
    ${EXTRA_ARGS}

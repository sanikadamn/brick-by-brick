#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${CHECKPOINT:?Set CHECKPOINT to your actual trained best.pt or last.pt}"
: "${AUDIT_OUT:?Set AUDIT_OUT to a new output directory}"
args=(--checkpoint "$CHECKPOINT" --out "$AUDIT_OUT" --device "${DEVICE:-cuda}" --precision "${PRECISION:-fp32}"
      --threshold "${THRESHOLD:-0.5}" --min-votes "${MIN_VOTES:-1}")
if [[ -n "${VOXEL_INPUT:-}" ]]; then
    args+=(--input "$VOXEL_INPUT" --input-key "${INPUT_KEY:-input}")
else
    args+=(--data "${DATA_DIR:-/opt/dlami/nvme/brick_project/prepared_joint85}" --split "${SPLIT:-test}" --index "${SAMPLE_INDEX:-0}")
fi
if [[ -n "${REFERENCE_KEY:-}" ]]; then args+=(--reference-key "$REFERENCE_KEY"); fi
if [[ -n "${MODEL_GRID:-}" ]]; then args+=(--model-grid "$MODEL_GRID"); fi
"${PYTHON_BIN:-python}" -m brickbybrick.viz.audit_checkpoint "${args[@]}" "$@"

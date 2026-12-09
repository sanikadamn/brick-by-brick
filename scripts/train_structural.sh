#!/usr/bin/env bash
# Fine-tune (INIT_FROM set) or train from scratch with the constraint-aware structural loss.
# Activate a CUDA-enabled PyTorch environment first, or set PYTHON_BIN. See STRUCTURAL_LOSS.md.
#   INIT_FROM=ckpts/joint85_best.pt RUN_NAME=structural_ft bash scripts/train_structural.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-/opt/dlami/nvme/brick-by-brick/prepared}"
RUN_NAME="${RUN_NAME:-brick_structural_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -n "${RESUME:-}" && -z "${RUN_DIR:-}" ]]; then
    RUN_DIR="$(dirname "$RESUME")"
fi
RUN_DIR="${RUN_DIR:-$PWD/runs/$RUN_NAME}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

[[ -f "$DATA_DIR/metadata.json" ]] || { echo "Prepared data missing: $DATA_DIR" >&2; exit 1; }

args=(
    --data "$DATA_DIR" --run-dir "$RUN_DIR" --run-name "$RUN_NAME"
    --device "${DEVICE:-cuda}" --precision "${PRECISION:-bf16}"
    --epochs "${EPOCHS:-12}" --batch-size "${BATCH_SIZE:-8}"
    --workers "${NUM_WORKERS:-2}" --threads "${CPU_THREADS:-2}"
    --base-channels "${BASE_CHANNELS:-32}" --blocks-per-stage "${BLOCKS_PER_STAGE:-2}"
    --dropout "${DROPOUT:-0.1}" --lr "${LR:-0.0001}" --min-lr "${MIN_LR:-0.000001}"
    --weight-decay "${WEIGHT_DECAY:-0.0001}"
    --occupancy-weight "${OCCUPANCY_WEIGHT:-1.0}" --joint-weight "${JOINT_WEIGHT:-0.0}"
    --overlap-weight "${OVERLAP_WEIGHT:-1.0}" --cover-weight "${COVER_WEIGHT:-5.0}"
    --connectivity-weight "${CONNECTIVITY_WEIGHT:-1.0}" --stability-weight "${STABILITY_WEIGHT:-0.5}"
    --overlap-form "${OVERLAP_FORM:-nll}"
    --connectivity-cap "${CONNECTIVITY_CAP:-4.0}"
    --preference-final-scale "${PREFERENCE_FINAL_SCALE:-1.0}"
    --select-metric "${SELECT_METRIC:-pipeline_invalid_structures}"
    --grad-clip "${GRAD_CLIP:-1.0}" --patience "${PATIENCE:-0}" --seed "${SEED:-42}"
    --max-train-batches "${MAX_TRAIN_BATCHES:-0}" --max-val-batches "${MAX_VAL_BATCHES:-0}"
    --pipeline-val-batches "${PIPELINE_VAL_BATCHES:-40}"
    --log-every "${LOG_EVERY:-50}" --wandb-mode "${WANDB_MODE:-disabled}"
)
if [[ -n "${INIT_FROM:-}" ]]; then args+=(--init-from "$INIT_FROM"); fi
if [[ "${AUGMENT_XY:-0}" == 1 ]]; then args+=(--augment-xy); fi
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
"$PYTHON_BIN" -m brickbybrick.structural.train "${args[@]}"
printf 'Training checkpoints: %s\n' "$RUN_DIR"

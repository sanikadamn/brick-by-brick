#!/usr/bin/env bash
# Activate your CUDA-enabled PyTorch environment before running this script.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-/opt/dlami/nvme/brick-by-brick/prepared}"
RUN_NAME="${RUN_NAME:-brick_unet_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -n "${RESUME:-}" && -z "${RUN_DIR:-}" ]]; then
    RUN_DIR="$(dirname "$RESUME")"
fi
RUN_DIR="${RUN_DIR:-$PWD/runs/$RUN_NAME}"
DEVICE="${DEVICE:-cuda}"
WANDB_MODE="${WANDB_MODE:-online}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/opt/dlami/nvme/brick-by-brick/wandb_cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-/opt/dlami/nvme/brick-by-brick/wandb_data}"

[[ -f "$DATA_DIR/metadata.json" ]] || { echo "Prepared data missing: $DATA_DIR" >&2; exit 1; }
"$PYTHON_BIN" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
if [[ "$DEVICE" == cuda ]]; then
    "$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "Activate a CUDA-enabled PyTorch environment"'
fi
if [[ "${VALIDATE_DATA:-0}" == 1 ]]; then
    "$PYTHON_BIN" -m brickbybrick.voxel.validate_data --data "$DATA_DIR"
fi

args=(
    --data "$DATA_DIR" --run-dir "$RUN_DIR" --run-name "$RUN_NAME"
    --device "$DEVICE" --precision "${PRECISION:-bf16}"
    --epochs "${EPOCHS:-100}" --batch-size "${BATCH_SIZE:-8}"
    --workers "${NUM_WORKERS:-2}" --threads "${CPU_THREADS:-2}"
    --base-channels "${BASE_CHANNELS:-48}" --blocks-per-stage "${BLOCKS_PER_STAGE:-2}"
    --dropout "${DROPOUT:-0.1}" --lr "${LR:-0.0003}" --min-lr "${MIN_LR:-0.000001}"
    --weight-decay "${WEIGHT_DECAY:-0.0001}"
    --occupancy-weight "${OCCUPANCY_WEIGHT:-1.0}"
    --type-weight "${TYPE_WEIGHT:-1.0}" --anchor-weight "${ANCHOR_WEIGHT:-1.0}"
    --occupancy-pos-weight "${OCCUPANCY_POS_WEIGHT:-1.0}"
    --anchor-beta "${ANCHOR_BETA:-1.0}"
    --accumulation-steps "${ACCUMULATION_STEPS:-1}" --grad-clip "${GRAD_CLIP:-1.0}"
    --drop-probability "${DROP_PROBABILITY:-0.0}" --add-probability "${ADD_PROBABILITY:-0.0}"
    --patience "${PATIENCE:-0}" --seed "${SEED:-42}"
    --visualize-every "${VISUALIZE_EVERY:-5}" --log-every "${LOG_EVERY:-20}"
    --wandb-project "${WANDB_PROJECT:-brick-by-brick}" --wandb-mode "$WANDB_MODE"
)
if [[ -n "${WANDB_ENTITY:-}" ]]; then args+=(--wandb-entity "$WANDB_ENTITY"); fi
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
if [[ "${LOG_CHECKPOINT:-0}" == 1 ]]; then args+=(--log-checkpoint); fi
"$PYTHON_BIN" -m brickbybrick.voxel.train "${args[@]}"

EVAL_DIR="${EVAL_DIR:-$RUN_DIR/evaluation_$(date -u +%Y%m%dT%H%M%SZ)}"
"$PYTHON_BIN" -m brickbybrick.voxel.evaluate \
    --checkpoint "$RUN_DIR/best.pt" --data "$DATA_DIR" --split test --out "$EVAL_DIR" \
    --device "$DEVICE" --precision "${PRECISION:-bf16}" \
    --batch-size "${EVAL_BATCH_SIZE:-${BATCH_SIZE:-8}}" \
    --workers "${NUM_WORKERS:-2}" --threads "${CPU_THREADS:-2}" \
    --save-samples "${SAVE_SAMPLES:-3}" --wandb-mode "$WANDB_MODE"
printf 'Training checkpoints: %s\nEvaluation results: %s\n' "$RUN_DIR" "$EVAL_DIR"

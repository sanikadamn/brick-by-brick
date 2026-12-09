#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-/opt/dlami/nvme/brick_project/prepared_joint85}"
RUN_NAME="${RUN_NAME:-brick_detr_v1}"
RUN_DIR="${RUN_DIR:-$HOME/brick_runs/$RUN_NAME}"
if [[ -n "${RESUME:-}" ]]; then RUN_DIR="$(dirname "$RESUME")"; fi
args=(--data "$DATA_DIR" --run-dir "$RUN_DIR" --run-name "$RUN_NAME"
  --epochs "${EPOCHS:-100}" --batch-size "${BATCH_SIZE:-4}" --workers "${WORKERS:-2}" --threads "${THREADS:-2}"
  --num-queries "${NUM_QUERIES:-0}" --base-channels "${BASE_CHANNELS:-32}" --hidden-dim "${HIDDEN_DIM:-128}"
  --decoder-layers "${DECODER_LAYERS:-4}" --heads "${HEADS:-8}" --blocks-per-stage "${BLOCKS_PER_STAGE:-2}"
  --dropout "${DROPOUT:-0.1}" --lr "${LR:-1e-4}" --min-lr "${MIN_LR:-1e-6}"
  --weight-decay "${WEIGHT_DECAY:-1e-3}" --warmup-epochs "${WARMUP_EPOCHS:-5}" --patience "${PATIENCE:-20}"
  --type-weight "${TYPE_WEIGHT:-1.0}" --anchor-weight "${ANCHOR_WEIGHT:-2.0}" --geometry-weight "${GEOMETRY_WEIGHT:-1.0}"
  --overlap-weight "${OVERLAP_WEIGHT:-0.0}" --coverage-weight "${COVERAGE_WEIGHT:-0.0}"
  --no-object-weight "${NO_OBJECT_WEIGHT:-0.1}" --auxiliary-weight "${AUXILIARY_WEIGHT:-0.5}"
  --match-type-cost "${MATCH_TYPE_COST:-1.0}" --match-anchor-cost "${MATCH_ANCHOR_COST:-2.0}"
  --temperature "${TEMPERATURE:-0.2}" --mask-chunk "${MASK_CHUNK:-32}"
  --grad-clip "${GRAD_CLIP:-1.0}" --accumulation-steps "${ACCUMULATION_STEPS:-1}"
  --drop-probability "${DROP_PROBABILITY:-0.0}" --add-probability "${ADD_PROBABILITY:-0.0}"
  --device "${DEVICE:-cuda}" --precision "${PRECISION:-bf16}" --seed "${SEED:-42}"
  --threshold "${THRESHOLD:-0.5}" --log-every "${LOG_EVERY:-20}" --visualize-every "${VISUALIZE_EVERY:-5}"
  --save-samples "${SAVE_SAMPLES:-3}" --max-train-batches "${MAX_TRAIN_BATCHES:-0}" --max-val-batches "${MAX_VAL_BATCHES:-0}"
  --wandb-project "${WANDB_PROJECT:-brick-by-brick}" --wandb-mode "${WANDB_MODE:-online}")
if [[ -n "${WANDB_ENTITY:-}" ]]; then args+=(--wandb-entity "$WANDB_ENTITY"); fi
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
if [[ "${AUGMENT_XY:-0}" == 1 ]]; then args+=(--augment-xy); fi
if [[ "${LOG_CHECKPOINT:-0}" == 1 ]]; then args+=(--log-checkpoint); fi
"$PYTHON_BIN" -m brickbybrick.detr.train "${args[@]}" "$@"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
EVAL_OUT="${EVAL_OUT:-$RUN_DIR/evaluation_${EVAL_SPLIT}_$(date -u +%Y%m%dT%H%M%SZ)}"
"$PYTHON_BIN" -m brickbybrick.detr.evaluate --checkpoint "$RUN_DIR/best.pt" --data "$DATA_DIR" \
  --split "$EVAL_SPLIT" --out "$EVAL_OUT" --batch-size "${BATCH_SIZE:-4}" \
  --workers "${WORKERS:-2}" --threads "${THREADS:-2}" --device "${DEVICE:-cuda}" \
  --precision "${PRECISION:-bf16}" --threshold "${THRESHOLD:-0.5}" \
  --save-samples "${SAVE_SAMPLES:-3}" --max-batches "${MAX_EVAL_BATCHES:-0}" \
  --wandb-mode "${WANDB_MODE:-online}"

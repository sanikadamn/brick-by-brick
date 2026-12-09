#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Self-contained synthetic data already shipped with the project; no downloads.
smoke_dir="${SMOKE_OUT:-$(mktemp -d /tmp/brick-detr-smoke.XXXXXX)}"
python_bin="${PYTHON_BIN:-python}"
"$python_bin" -m unittest discover -s tests -p 'test_detr_geometry.py' -v
"$python_bin" -m unittest discover -s tests -p 'test_detr_torch.py' -v
# Use tiny model, complete one epoch, exercise checkpoint evaluation and audit.
DATA_DIR=examples/synthetic_prepared \
RUN_DIR="$smoke_dir/run" RUN_NAME=detr_smoke \
EPOCHS=1 BATCH_SIZE=1 BASE_CHANNELS=4 HIDDEN_DIM=16 HEADS=2 DECODER_LAYERS=2 BLOCKS_PER_STAGE=1 \
NUM_QUERIES=0 WORKERS=0 THREADS=1 DEVICE="${DEVICE:-cpu}" PRECISION=fp32 \
WANDB_MODE=disabled VISUALIZE_EVERY=0 SAVE_SAMPLES=0 WARMUP_EPOCHS=0 \
RESUME= EVAL_SPLIT=val PYTHON_BIN="$python_bin" \
bash scripts/train_and_evaluate_detr.sh
"$python_bin" -m brickbybrick.detr.audit --checkpoint "$smoke_dir/run/best.pt" \
  --data examples/synthetic_prepared --split val --index 0 \
  --out "$smoke_dir/audit" --device "${DEVICE:-cpu}" --precision fp32 --no-plot
"$python_bin" -m brickbybrick.common.shrink_bricks --audit-dir "$smoke_dir/audit" --out "$smoke_dir/repaired" --no-plot
printf 'Smoke test output: %s\n' "$smoke_dir"

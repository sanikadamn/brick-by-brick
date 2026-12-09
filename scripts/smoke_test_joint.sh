#!/usr/bin/env bash
# No W&B account or real dataset needed. Uses CPU unless DEVICE=cuda is set.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
SMOKE_ROOT="${SMOKE_ROOT:-$PWD/smoke_joint_$(date -u +%Y%m%dT%H%M%SZ)}"
"$PYTHON_BIN" tests/make_smoke_data.py --out "$SMOKE_ROOT"
"$PYTHON_BIN" -m unittest discover -s tests -v
"$PYTHON_BIN" -m brickbybrick.joint.train --data "$SMOKE_ROOT/prepared" --run-dir "$SMOKE_ROOT/run" \
    --run-name smoke --epochs 2 --base-channels 4 --blocks-per-stage 1 --dropout 0 \
    --batch-size 2 --workers 0 --threads 2 --device "${DEVICE:-cpu}" --precision fp32 \
    --max-train-batches 2 --max-val-batches 1 --accumulation-steps 2 \
    --visualize-every 1 --log-every 1 --wandb-mode disabled
"$PYTHON_BIN" -m brickbybrick.joint.evaluate --checkpoint "$SMOKE_ROOT/run/best.pt" \
    --data "$SMOKE_ROOT/prepared" --out "$SMOKE_ROOT/evaluation" --split test \
    --batch-size 2 --workers 0 --device "${DEVICE:-cpu}" --precision fp32 --wandb-mode disabled
printf 'Smoke-test outputs: %s\n' "$SMOKE_ROOT"

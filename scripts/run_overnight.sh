#!/usr/bin/env bash
# Overnight experiment queue for the brick-by-brick paper, single aws2 T4.
# Runs sequentially (one GPU). Each step is wrapped so a failure is logged and
# the queue continues. Progress markers (STEP_START / STEP_DONE / STEP_FAIL) let
# the monitor parse state. Launch with:
#   cd /opt/dlami/nvme/brick-by-brick && nohup bash scripts/run_overnight.sh > runs/overnight.log 2>&1 &
set -u
cd /opt/dlami/nvme/brick-by-brick
PY=/opt/pytorch/bin/python
export PYTHONUNBUFFERED=1
LOG() { echo "[$(date +%H:%M:%S)] $*"; }

run_step() {
  local name="$1"; shift
  LOG "STEP_START $name :: $*"
  if "$@"; then LOG "STEP_DONE $name"; else LOG "STEP_FAIL $name (exit $?)"; fi
}

# --- 0. Rotational-equivariance study on val (headline result) ---
rm -rf runs/equiv_val
run_step equiv_val $PY scripts/equivariance_eval.py --data prepared --split val \
  --models unet joint85 detr --group c4 --out runs/equiv_val

# --- 1. Held-out TEST-set buildability for the 3 learned models ---
rm -rf brick_audits/test_comparison
run_step test_buildability $PY -m brickbybrick.viz.compare_validation \
  --data prepared_test --out brick_audits/test_comparison \
  --unet-checkpoint ckpts/unet_best.pt --joint-checkpoint ckpts/joint85_best.pt \
  --detr-checkpoint ckpts/detr_best.pt --device cuda --batch-size 8

# --- 2. Equivariance on the TEST split (generalization of the equivariance study) ---
rm -rf runs/equiv_test
run_step equiv_test $PY scripts/equivariance_eval.py --data prepared --split test \
  --models unet joint85 detr --group c4 --out runs/equiv_test

# --- 3. DETR D4-augmented fine-tune (warm start from baseline) ---
rm -rf runs/detr_aug_ft
run_step detr_aug_ft $PY -m brickbybrick.detr.train --data prepared --run-dir runs/detr_aug_ft \
  --run-name detr_aug_ft --init-from ckpts/detr_best.pt --augment-xy \
  --epochs 15 --warmup-epochs 1 --lr 5e-5 --min-lr 1e-6 --batch-size 16 \
  --num-queries 416 --base-channels 32 --hidden-dim 128 --decoder-layers 4 \
  --max-train-batches 400 --wandb-mode disabled --workers 4

# --- 4. DETR fine-tune WITHOUT augmentation (matched-budget control) ---
rm -rf runs/detr_noaug_ft
run_step detr_noaug_ft $PY -m brickbybrick.detr.train --data prepared --run-dir runs/detr_noaug_ft \
  --run-name detr_noaug_ft --init-from ckpts/detr_best.pt \
  --epochs 15 --warmup-epochs 1 --lr 5e-5 --min-lr 1e-6 --batch-size 16 \
  --num-queries 416 --base-channels 32 --hidden-dim 128 --decoder-layers 4 \
  --max-train-batches 400 --wandb-mode disabled --workers 4

# --- 5. Re-evaluate equivariance for both fine-tuned DETR checkpoints ---
for tag in aug noaug; do
  ck=runs/detr_${tag}_ft/best.pt
  if [ -f "$ck" ]; then
    rm -rf runs/equiv_detr_${tag}
    run_step equiv_detr_${tag} $PY scripts/equivariance_eval.py --data prepared --split val \
      --models detr --detr "$ck" --group c4 --out runs/equiv_detr_${tag}
  else
    LOG "STEP_SKIP equiv_detr_${tag} (no checkpoint $ck)"
  fi
done

# --- 6. Buildability (val) for both fine-tuned DETR checkpoints ---
for tag in aug noaug; do
  ck=runs/detr_${tag}_ft/best.pt
  if [ -f "$ck" ]; then
    rm -rf brick_audits/val_detr_${tag}
    run_step build_detr_${tag} $PY -m brickbybrick.viz.compare_validation --data prepared \
      --out brick_audits/val_detr_${tag} --unet-checkpoint ckpts/unet_best.pt \
      --joint-checkpoint ckpts/joint85_best.pt --detr-checkpoint "$ck" \
      --device cuda --batch-size 8
  fi
done

LOG "QUEUE_COMPLETE"

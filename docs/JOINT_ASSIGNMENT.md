# Joint brick assignment extension (85 classes)

All original files are retained byte-for-byte. Only new files are added. Your
original model, trainer, dataset preparation, scripts, results and checkpoints
remain the comparison baseline.

**Correction:** the earlier suggested count of 93 was an arithmetic error.
For the actual 14 oriented footprints there are **85** valid (type, position)
classes: `1+2+2+4+4+6+6+8+8+4+8+8+12+12`. No brick sizes are added or removed.

## Run on your existing prepared data

Activate the same PyTorch >=2.3 environment used by your current trainer. No new
packages are needed beyond the original training requirements. From the project
root, first run the optional small synthetic end-to-end check:

```bash
DEVICE=cuda bash scripts/smoke_test_joint.sh
```

Start a fresh joint-model experiment:

```bash
unset RESUME
MODEL_VARIANT=joint85 \
DATA_DIR=/opt/dlami/nvme/brick_project/prepared \
RUN_DIR="$HOME/brick_runs/joint85_c32_v1" \
RUN_NAME=joint85_c32_v1 \
WANDB_PROJECT=brick-by-brick \
BASE_CHANNELS=32 \
BLOCKS_PER_STAGE=2 \
DROPOUT=0.1 \
EPOCHS=100 \
PATIENCE=10 \
BATCH_SIZE=8 \
OCCUPANCY_WEIGHT=0.1 \
JOINT_WEIGHT=1.0 \
TYPE_AUX_WEIGHT=0.0 \
EVAL_SPLIT=val \
bash scripts/run_experiment.sh
```

`MODEL_VARIANT=original` dispatches to your untouched original launcher.
For a controlled comparison set `BASE_CHANNELS=32` for both models, use the same
seed/splits and compare best validation checkpoints. The old launcher retains
its original test-evaluation behavior. The new joint launcher defaults to
validation; set `EVAL_SPLIT=test` only for your final chosen experiment.

You can also invoke `bash scripts/train_and_evaluate_joint.sh` directly.
This retains mixed precision, gradient accumulation, optimizer/scheduler state,
W&B logging, best/last checkpoints, early stopping, plots, and NPZ exports.
Online W&B needs your existing `wandb login`; `WANDB_MODE=offline` or `disabled`
is supported. Best checkpoints are selected by weighted validation loss.

## New representation

At an occupied voxel `(x,y,z)`, the original targets give oriented type `t` and
anchor offset `(dx,dy,dz)`. Set `rx=-dx`, `ry=-dy`; `dz` must be zero because the
inventory contains only one-layer bricks. A class describes `(t,rx,ry)`.

For footprint `(sx,sy)`:

```
0 <= rx < sx
0 <= ry < sy
joint_id = START[t] + ry*sx + rx
```

`START[t]` is the sum of the areas of all preceding oriented types in the
original `core.FOOTPRINTS` order. `joint_encoding.TABLE` is the authoritative
85-row lookup table. Zero is a valid foreground class; background is `-100`.
Spatial arrays use Z,Y,X; vector channels use X,Y,Z, as in your original code.

Example: `2x4 (3,5,7)`, voxel `(4,8,7)`, type ID 10, `(rx,ry)=(1,3)`.
The class is `START[10]+7 = 52`; it decodes to type 10 and anchor `(3,5,7)`.

The model's shared residual U-Net backbone is the same architecture as your
baseline, with 32 base channels by default. The independent type and continuous
anchor heads are replaced by one 85-logit head. Occupancy still has its own head.
The winning joint class determines BOTH type and offset at a voxel. Absolute
anchors are computed by adding voxel coordinates. There is no rounding of
continuous anchor predictions, and no averaging across incompatible classes.

This is a change of prediction representation/head, not an entirely different
backbone. A compact backbone provides a useful controlled experiment for the
observed overfitting. Improved generalization is not guaranteed.

## Data conversion: lazy by default, optional materialization

`joint_dataset.py` loads the original archives and derives `joint_class` from
clean target labels on each access. Input corruption never changes the targets.
Existing prepared data can be used immediately; no re-download is required.

For inspection or portability, materialize the new labels into a separate folder:

```bash
python -m brickbybrick.joint.prepare \
    --data /opt/dlami/nvme/brick_project/prepared \
    --out /opt/dlami/nvme/brick_project/prepared_joint85
```

The converter copies the original fields and manifests, adds `joint_class` to
each archive, writes `joint_vocabulary.json`, and checks exact type/offset round
trips. It refuses existing destinations and destinations nested inside the
source. Original archives are never written. The additional copy needs storage.

Either directory works with the joint trainer. The loader deliberately derives
labels from the original targets in either case; materialized labels are an
export for inspection, not a caching optimization. Shapes and splits remain
identical. The same canonical-layout requirement as your baseline applies.

## Losses and arguments

Default objective:

```
L = OCCUPANCY_WEIGHT * BCE(occupancy_logits, occupancy)
  + JOINT_WEIGHT * CE(joint_logits, joint_class)
  + TYPE_AUX_WEIGHT * CE(type_marginal_logits, brick_type)
```

Defaults: `0.1`, `1.0`, `0.0`. The third term is optional and logged even when its
weight is zero. Type marginal logits are computed using log-sum-exp over all
within-brick positions of each type. This auxiliary loss is differentiable and
backpropagates into the same joint head; it is not a separate output head.

Joint and type auxiliary losses ignore background, average foreground cells
within each object, and then average objects. Occupancy uses the native 20-cube
region, excluding extra 32-cube padding. Empty foreground produces zero joint
and auxiliary loss. Computation uses float32 for loss reductions.

There is **no anchor regression loss** in the joint model. `ANCHOR_WEIGHT` and
`TYPE_WEIGHT` continue to apply only to the original model. Joint-class CE
supervises the anchor position and type together. Uniform 85-class predictions
have a foreground CE of approximately `ln(85)=4.443`; this loss is not numerically
comparable to the old 14-class CE plus Smooth L1 objective.

| Bash variable | Direct `train_joint.py` flag | Default |
|---|---|---:|
| OCCUPANCY_WEIGHT | --occupancy-weight | 0.1 |
| JOINT_WEIGHT | --joint-weight | 1.0 |
| TYPE_AUX_WEIGHT | --type-aux-weight | 0.0 |
| BASE_CHANNELS | --base-channels | 32 |
| BLOCKS_PER_STAGE | --blocks-per-stage | 2 |
| DROPOUT | --dropout | 0.1 |
| LR | --lr | 0.0003 |
| WEIGHT_DECAY | --weight-decay | 0.0001 |
| PATIENCE | --patience | 10 |
| BATCH_SIZE | --batch-size | 8 |
| ACCUMULATION_STEPS | --accumulation-steps | 1 |

Other original runtime flags remain supported (workers, seed, precision, logging,
noise, and smoke-test batch limits). Start with auxiliary type weight zero;
`TYPE_AUX_WEIGHT=0.25` is a possible separate ablation, not a tuned default.
Using type marginals for the auxiliary loss does not change inference: both
reported type and anchor always come from the same winning JOINT class.

Resume with `RESUME=/absolute/path/to/joint_run/last.pt`. Joint checkpoints are
tagged `joint85_v1` and cannot be resumed with the original trainer or vice versa.
As before, resume restores saved architecture, losses, and epoch budget. Start
a new run to change these. Keep best.pt next to last.pt. This update does not
fetch real weights for any Git LFS pointer files present in the supplied archive.

## Evaluation and comparisons

```bash
python -m brickbybrick.joint.evaluate \
  --checkpoint "$HOME/brick_runs/joint85_c32_v1/best.pt" \
  --data /opt/dlami/nvme/brick_project/prepared \
  --split val --out "$HOME/brick_runs/joint85_c32_v1/extra_val" \
  --device cuda --wandb-mode online
```

The original occupancy, foreground type, anchor MAE, rounded-anchor accuracy,
joint accuracy and exact-reference metrics are retained. Added metric:
`joint_class_accuracy_fg`, the fraction of target-occupied cells with the exact
85-way assignment correct, irrespective of predicted occupancy. Existing
`joint_accuracy_fg` also requires correct predicted occupancy.

Saved prediction NPZ files now additionally contain `target_joint_class` and
`pred_joint_class`. The plots retain input/target/predicted occupancy, types,
and anchor errors. Hard-decoded `brick_type` tensors returned by the joint model
are one-hot compatibility scores for the original metric/plot API, NOT calibrated
14-class logits. Training losses use `joint_logits` directly.

Compare validation type accuracy, XY anchor MAE, joint accuracy and occupancy IoU
across representations. Do not compare weighted loss totals across different
objectives or select hyperparameters based on repeated test evaluations.

Local type/offset compatibility is guaranteed by the lookup. Global brick
consistency, in-bounds extent, absence of overlap, connectivity, and physical
stability are NOT guaranteed. Adjacent voxels can still vote for incompatible
bricks. Background anchor predictions have no meaning. Alternative valid layouts
can still score poorly against the selected reference; this representation does
not resolve that ambiguity.

## Added files

- `joint_encoding.py`: NumPy vocabulary and exact encoding/decoding.
- `joint_dataset.py`, `prepare_joint.py`: lazy labels and optional separate export.
- `joint_model.py`, `joint_losses.py`: model and weighted objectives.
- `joint_metrics.py`, `joint_plots.py`, `joint_runtime.py`: evaluation integration.
- `train_joint.py`, `evaluate_joint.py`: standalone entry points.
- `scripts/run_experiment.sh`: original/joint85 selector.
- `scripts/train_and_evaluate_joint.sh`, `scripts/smoke_test_joint.sh`.
- `tests/test_joint.py`, `tests/test_joint_launch.py`.

## Validation status

Run `python -m unittest discover -s tests -p 'test_joint*.py' -v`.
The new NumPy and launcher tests execute without PyTorch. Torch-dependent tests
cover model shapes, joint decoding, gradients, analytical loss values, background
masking and the existing-data loader. They are skipped in the authoring environment
because PyTorch is not installed. Actual GPU training and W&B uploads are not
verified here; run the supplied GPU smoke test before a full experiment.

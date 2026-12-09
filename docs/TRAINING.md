# Train the brick-partition 3D U-Net

This extension uses the **existing prepared `.npz` files and train/val/test
manifests**. You do not need to download or preprocess the data again. Keep the
whole package together: training imports the existing `dataset.py` and `core.py`.

The old preparation commands remain available. `train.py` uses the new
`WeightedVoxelLoss` in `losses.py`; the old `dataset.dense_losses` function remains
only for compatibility with the earlier batch demonstration.

## Quick start on your AWS g6.xlarge

Activate your existing CUDA-enabled PyTorch environment. Then, from the extracted
`stabletext2brick_data` code directory:

```bash
python -m pip install -r requirements-training.txt
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
nvidia-smi

# Authenticate once for online experiment logging. Do not put your key in scripts.
wandb login

# Recommended first: small synthetic end-to-end check, without W&B uploads.
DEVICE=cuda bash scripts/smoke_test.sh

# Train on your existing data, then evaluate best.pt on the test split.
DATA_DIR=/opt/dlami/nvme/brick-by-brick/prepared \
RUN_NAME=brick_unet_v1 \
WANDB_PROJECT=brick-by-brick \
OCCUPANCY_WEIGHT=1.0 \
TYPE_WEIGHT=1.0 \
ANCHOR_WEIGHT=1.0 \
bash scripts/train_and_evaluate.sh
```

The GPU build of **PyTorch >=2.3** must already be installed. The small training
requirements file intentionally does not replace the GPU torch installation on
your DLAMI. The full `requirements.txt` includes torch for new environments.
If CUDA is unavailable, the AWS launch script stops rather than silently running
the whole training job on CPU. The synthetic smoke script defaults to CPU unless
`DEVICE=cuda` is provided; it uses a much smaller U-Net.

Set `WANDB_ENTITY=your-team` if you want a particular W&B team/account. If you
do not want online logging, use `WANDB_MODE=offline` or `WANDB_MODE=disabled`.

Run outputs default to `runs/<RUN_NAME>` inside your code directory. Set `RUN_DIR`
to a location on persistent storage if your code itself is on ephemeral storage:

```bash
DATA_DIR=/opt/dlami/nvme/brick-by-brick/prepared \
RUN_DIR="$HOME/brick_runs/brick_unet_v1" \
RUN_NAME=brick_unet_v1 \
bash scripts/train_and_evaluate.sh
```

The data and W&B transfer cache can live on NVMe; keep valuable checkpoints on
persistent storage or upload the best checkpoint using `LOG_CHECKPOINT=1`.
W&B scalar logging alone does **not** upload model weights. Confirm that your
chosen checkpoint location is on the intended volume.

## Model architecture

The model is a residual 3D U-Net with a shared encoder/decoder and three separate
prediction heads. It is nonautoregressive: it predicts all voxels in one pass.

| Stage | Spatial size for native input | Channels |
|---|---|---:|
| Input | 20×20×20 | 1 |
| Encoder 0 | 20×20×20 | 48 |
| Encoder 1 | 10×10×10 | 96 |
| Encoder 2 | 5×5×5 | 192 |
| Bottleneck | 3×3×3 | 384 |
| Decoder 2 + encoder skip | 5×5×5 | 192 |
| Decoder 1 + encoder skip | 10×10×10 | 96 |
| Decoder 0 + encoder skip | 20×20×20 | 48 |
| Occupancy head | 20×20×20 | 1 logit |
| Oriented brick-type head | 20×20×20 | 14 logits |
| Anchor-offset head | 20×20×20 | 3 real coordinates |

Every encoder, bottleneck, and decoder stage contains two residual blocks by
default. Each block has two 3×3×3 convolutions, GroupNorm, SiLU, and spatial dropout.
A 1×1×1 projection handles changes in channel count. GroupNorm avoids relying on
large per-GPU batches. Downsampling uses max pooling with `ceil_mode=True`;
upsampling uses trilinear interpolation to the exact encoder-skip size before
concatenation, so the odd 5→3 stage is handled explicitly.

Each task head has its own 3×3×3 convolution, GroupNorm, SiLU, and final 1×1×1
projection. There are **26,753,490 trainable parameters** in the default model,
as calculated from the layer definitions; a runtime test checks this count.
The same architecture accepts the optional 32³ padded prepared data.

`BASE_CHANNELS=32` reduces model size. `BASE_CHANNELS=64` enlarges it; test that
configuration's memory usage before launching a long run. `BLOCKS_PER_STAGE=1`
is another useful smaller baseline.

The output dictionary is:

```python
{
    'occupancy':     Tensor[B, 1,  Z, Y, X],  # raw logits
    'brick_type':    Tensor[B, 14, Z, Y, X],  # raw logits
    'anchor_offset': Tensor[B, 3,  Z, Y, X],  # grid units, XYZ channel order
}
```

The anchor is parameterized by an offset. For a voxel at `(x,y,z)`,
`absolute_anchor = (x,y,z) + predicted_offset`. This predicts precisely the
anchor target from the earlier package; `offsets_to_absolute` performs the
conversion and evaluation exports both representations. Do not apply sigmoid
to anchor offsets: they can be negative. Because all dataset bricks occupy one
Z layer, their ground-truth Z offsets are zero. The model still predicts three
coordinates, and evaluation reports XY error separately.
Predicted anchors in background are undefined; interpret them using the predicted
occupancy mask. Exporting raw anchor arrays does not make every voxel a brick.

## Exactly three independently weighted losses

```
L_total = occupancy_weight × L_occupancy
        + type_weight      × L_type
        + anchor_weight    × L_anchor
```

| Loss | Implementation | Supervised voxels |
|---|---|---|
| Occupancy | Binary cross-entropy with logits | Native 20³ domain, foreground and background |
| Brick type | 14-class cross-entropy | Target-occupied cells; background label -100 ignored |
| Anchor | Smooth L1 on XYZ anchor offsets | Target-occupied cells only |

Each component is averaged **per object**, then averaged across objects in the
batch. Thus large structures do not automatically dominate type/anchor loss.
Anchor loss averages the three coordinate errors per occupied voxel. This differs
slightly from the original demonstration loss's global foreground reduction.
All loss reductions are performed in float32 even when the network uses mixed
precision. Extra high-side padding in a 32³ grid is excluded from occupancy
loss and metrics; type/anchor background is already masked.

The three coefficients default to `1,1,1`. They must be finite and nonnegative,
and at least one must be positive. A zero coefficient disables that task's
gradient contribution; its raw loss is still reported for diagnosis.

Example prioritizing partition prediction:

```bash
RUN_NAME=brick_unet_partition \
OCCUPANCY_WEIGHT=0.25 TYPE_WEIGHT=1.0 ANCHOR_WEIGHT=2.0 \
bash scripts/train_and_evaluate.sh
```

These are starting hyperparameters, not validated optima. Compare configurations
on the validation set. `OCCUPANCY_POS_WEIGHT` separately controls foreground
weighting *within* BCE; it defaults to 1. `ANCHOR_BETA=1` controls the Smooth L1
transition in grid units. Neither introduces a fourth task loss.

## Defaults for g6.xlarge

AWS lists g6.xlarge with one NVIDIA L4 GPU, 24 GB GPU memory, 4 vCPUs, and 16 GiB
host RAM. The code starts with the following settings; it has not been benchmarked
on your instance and does not promise a particular runtime or peak memory use.

| Setting | Default |
|---|---:|
| Base channels | 48 |
| Blocks per stage | 2 |
| Batch size | 8 |
| DataLoader workers | 2 |
| CPU threads | 2 |
| Precision | BF16 autocast on CUDA |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Epochs | 100 |
| Learning-rate schedule | Cosine, minimum 0.000001 |
| Gradient norm clipping | 1.0 |
| Gradient accumulation | 1 |
| Early stopping | Disabled; `PATIENCE=20` enables it |

Data is loaded lazily from NPZ archives. It is not copied wholesale into RAM or
GPU memory. `NUM_WORKERS=2` leaves CPU capacity for the training process and
decompression; increasing workers need not help on four vCPUs.

If GPU memory is tight, especially with another job using the GPU:

```bash
RUN_NAME=brick_unet_small_batch \
BATCH_SIZE=2 ACCUMULATION_STEPS=4 \
bash scripts/train_and_evaluate.sh
```

The effective batch is normally 8. The final partial accumulation group is
normalized by its actual sample count. Also consider `BASE_CHANNELS=32`.
The training log reports peak allocated GPU memory, not every allocation made
by the CUDA driver or other processes. Use `nvidia-smi` for the broader picture.
`PRECISION=fp16` uses gradient scaling; `PRECISION=fp32` disables autocast.

## W&B logging and local outputs

Configurable variables include `WANDB_PROJECT`, `WANDB_ENTITY`, `RUN_NAME`, and
`WANDB_MODE`. The saved 3DFA archive available during implementation contained no
W&B-specific code, so this uses a standard explicit experiment-logging interface.

Logged values include:

- Each raw task loss, weighted task contribution, and weighted total for train/val.
- Per-step loss values, optimizer step, learning rate, and pre-clipping gradient norm.
- Occupancy IoU/precision/recall/F1, foreground type accuracy, anchor errors,
  joint correctness, and exact reference agreement.
- Epoch duration, training throughput, and peak allocated GPU memory on CUDA.
- Target/prediction images every five epochs by default, including the first epoch.
- Best epoch and validation score in the run summary.

Evaluation creates a separate W&B run with `job_type=eval-test` and the same group
name as training. It records the source training run ID and checkpoint. This
keeps training and held-out test reporting separate. It does not modify weights.

```text
runs/<RUN_NAME>/
    config.json                  # effective configuration
    metrics.jsonl                # epoch-level train/val metrics, append-only
    best.pt                      # lowest weighted validation loss
    last.pt                      # latest completed epoch
    predictions/                 # validation PNGs + raw NPZ predictions
    wandb/                       # W&B local files, when logging is enabled
    evaluation_<timestamp>/
        metrics.json             # test metrics, class support/confusion matrix
        predictions/             # test PNGs + raw NPZ predictions
```

Epoch losses weight each object equally. Accuracy and MAE metrics pool foreground
voxels across the dataset; therefore they are not the same reduction as the loss.
Training curves reflect the changing model and optional noisy training inputs;
validation uses the final model of that epoch and clean inputs.

`LOG_CHECKPOINT=1` uploads the final best checkpoint as a W&B artifact. It includes
optimizer state for resuming and can be substantially larger than weights alone.
When disabled, checkpoints stay local. W&B initialization errors are surfaced;
the code does not silently discard logging if authentication fails.

## Resume an interrupted run

Checkpoints are written at completed epoch boundaries using a temporary file
followed by a rename. `last.pt` contains model, optimizer, cosine scheduler,
gradient scaler, epoch/step counters, best-validation tracking, and configuration.

```bash
RESUME="$HOME/brick_runs/brick_unet_v1/last.pt" \
DATA_DIR=/opt/dlami/nvme/brick-by-brick/prepared \
WANDB_MODE=online \
bash scripts/train_and_evaluate.sh
```

The run directory is inferred from the resume path. Keep `best.pt` beside
`last.pt`. The original model/loss settings, batch size, learning rate, epoch
budget, and seed are restored from the checkpoint. To change them, start a new
experiment; setting a new loss coefficient while resuming will not replace the
saved objective. Runtime data location, device, worker/thread counts, W&B mode,
and checkpoint-upload preference can be changed. Evaluation settings come from
the evaluation CLI and stored checkpoint losses/model settings.

Resume from `last.pt`. The current partial epoch will be repeated after a crash.
Epoch-local seeds reproduce input shuffling and random operations for fixed
worker/hardware/software settings; bitwise CUDA reproducibility is not promised.
Worker-count changes can change stochastic input corruption. W&B online resumes
reuse the saved run ID. Offline resumes create separate local log segments and
are not automatically merged. If training has already finished its saved epoch
budget, the shell pipeline proceeds to evaluation.

The data fingerprint covers metadata and split manifests, not the content of
every NPZ file. Moving the same prepared dataset to a new directory is supported;
changing manifests is rejected on resume/evaluation. Use `validate_data.py` for
an exhaustive archive/label check when needed (`VALIDATE_DATA=1` in the launcher).

## Evaluation only

```bash
python -m brickbybrick.voxel.evaluate \
    --checkpoint "$HOME/brick_runs/brick_unet_v1/best.pt" \
    --data /opt/dlami/nvme/brick-by-brick/prepared \
    --split test \
    --out "$HOME/brick_runs/brick_unet_v1/test_evaluation" \
    --device cuda --precision bf16 --batch-size 8 --workers 2 \
    --wandb-mode online
```

Use a fresh evaluation output directory. The occupancy threshold defaults to 0.5;
if tuning it, use validation and then fix it before test evaluation. Evaluation
loads the model configuration and loss weights from the checkpoint automatically.
The final pipeline evaluates the entire test split. `--max-batches` and the
training batch-limit flags are only for smoke tests; result files explicitly flag
limited runs. `--save-samples` saves up to that many examples from the first
evaluation batch; increase batch size if you want more images in one run.

Metric definitions:

- `type_accuracy_fg`: type correctness on target-occupied cells, regardless of
  predicted occupancy, to isolate the type head's behavior.
- `anchor_mae_xyz_fg` / `anchor_mae_xy_fg`: continuous offset error in grid units
  on target-occupied cells. Translation to absolute anchors gives the same error.
- `anchor_rounded_accuracy_fg`: all three rounded predicted offsets equal the
  ground truth at a foreground voxel; rounding is only used for metrics.
- `joint_accuracy_fg`: occupancy, oriented type, and rounded anchor all correct
  together at a target foreground voxel. False-positive occupancy is captured
  separately by IoU/precision.
- `exact_reference_fraction`: complete native occupancy and every foreground
  type/rounded anchor match the selected dataset reference.

This is **dense prediction evaluation**, not a guarantee of a buildable assembly.
No brick-vote reconciliation, overlap repair, connectivity optimization, or
physical stability solver is implemented. A different valid partition can score
poorly against the chosen reference. Keep these limitations explicit in the
course project's evaluation.

## Input noise and ambiguity

Clean input occupancy equals target occupancy, so occupancy prediction is an easy
task in this baseline. High occupancy IoU alone is not evidence of learned brick
partitioning. Keep type and anchor metrics central to your experiments.

`DROP_PROBABILITY=0.02 ADD_PROBABILITY=0.001` enables illustrative training-only
occupancy corruption; validation/test inputs stay clean. This does not establish
robustness to real image-to-3D reconstruction errors. To measure that, build a
separate realistic noisy-input evaluation protocol later.

The trainer requires the previous preprocessing package's `canonical` layout
policy. It rejects `all` because a deterministic network with independent losses
can otherwise see conflicting targets for identical inputs. Canonical references
remove duplicate-label conflicts in this baseline but do not resolve all
multimodal ambiguity or impose a valid structured decoding constraint.

## Checks and execution status

```bash
python -m unittest discover -s tests -v
bash scripts/smoke_test.sh
```

Added tests cover native/padded U-Net shapes, parameter count, weighted sums,
analytically known losses, masked/background gradients, empty foreground, bad
weights, perfect-prediction metrics, XY versus XYZ error, model/optimizer
checkpoint continuation, gradient flow, and W&B initialization contracts.

In the authoring environment, Python source compilation and bash syntax checks
passed, the synthetic split generator ran successfully, and the 18 NumPy data
tests plus three bash orchestration tests passed. The latter use a recording
stand-in to check arguments, resume paths, and failure propagation; they do not
execute the neural model. PyTorch and W&B were unavailable and package downloads were blocked.
The 14 torch-dependent tests were skipped, including the earlier data-loader test.
The end-to-end training smoke script, actual GPU training, CUDA memory use, and
live W&B uploads were **not executed here**. Run the supplied smoke script in your
AWS environment before the full experiment. No trained weights are included.

## Primary references

- AWS G6 specifications: https://aws.amazon.com/ec2/instance-types/g6/
- PyTorch automatic mixed precision: https://docs.pytorch.org/docs/2.6/amp.html
- W&B SDK: https://github.com/wandb/wandb
- Dataset representation and source attribution: see `README.md`.

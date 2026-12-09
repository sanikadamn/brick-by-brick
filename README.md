<p align="center">
  <img src="docs/assets/bunny_build.gif" width="430" alt="Stanford bunny assembled brick by brick">
  <br>
  <em>The Stanford bunny reconstructed by our <strong>Joint85</strong> model (the joint dense U-Net that predicts occupancy, oriented brick type, and owning-brick anchor in one pass), then audit-repaired and replayed in grounded build order. Brick shade encodes footprint, from 1×1 (lightest) to 2×6 (darkest), in legend order.</em>
  <br>
  <a href="https://sanikadamn.github.io/brick-by-brick/">Interactive version on the project page</a>
</p>

# StableText2Brick → dense voxel supervision

This package prepares the BrickGPT dataset for a **nonautoregressive 3D dense
prediction model**. It does not use BrickGPT's language model or train an
image-to-3D model. All brick assignments come from the observed dataset layouts.

The basic pair is:

**union of all brick volumes → occupancy, oriented brick type, owning-brick anchor**

The files include downloading, exact voxelization, train/validation/test splitting,
PyTorch batching, masked losses, correctness tests, and input/target plots.
Python 3.10+ is recommended. Run commands from this directory.

## Repository layout

```
brickbybrick/        importable package (run modules with: python -m brickbybrick.<...>)
  core.py            shared geometry, encoding, validation
  common/            backbone U-Net, base dataset, metrics, brick audit + repair (shared)
  voxel/             original direct dense U-Net pipeline
  joint/             Joint85: the main joint occupancy / type / anchor model
  detr/              DETR-style set-prediction baseline
  structural/        constraint-aware structural loss and its trainer
  reconstruct/       mesh / multi-view image -> voxels -> bricks, plus rendering
  viz/               visualization and cross-model analysis
baselines/           non-learned packers (greedy, BrickGPT) and the comparison harness
scripts/             shell drivers and standalone helper scripts
tests/               unittest suite:  python -m unittest discover -s tests
docs/                design notes, pipeline docs, figures, and the project page
requirements/        base.txt plus task-specific dependency sets
```

## 1. Install and run on the full dataset

Install PyTorch appropriate for your machine if you already have a CUDA-specific
environment; the commands below otherwise install the default PyPI package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/base.txt
python -m pip install -e .            # makes the brickbybrick package importable

python scripts/download.py --out data/raw
python -m brickbybrick.voxel.prepare --raw data/raw --out data/prepared
python -m brickbybrick.voxel.validate_data --data data/prepared
python -m brickbybrick.viz.visualize --data data/prepared --out previews --count 3
python -m brickbybrick.voxel.example_batch --data data/prepared --batch-size 8
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\activate` instead. A GPU is not required
for downloading, preprocessing, visualization, or the small batch demonstration.
Use fresh output directories: scripts refuse to overwrite existing datasets.
If a download is interrupted, its `.partial` file is not a finished JSONL file;
rerun into a new directory. The current downloader does not resume partial exports.

The downloader resolves the Hugging Face repository to a commit SHA and records
it in `download_metadata.json`. To reproduce a run, pass `--revision SHA`.
It streams Parquet files while selecting just the ID, category, caption, and
brick columns. This avoids materializing the large stability-score arrays.
It writes compact `train.jsonl` and `test.jsonl` exports to disk, so preprocessing
does not need network access. The public data does not require the gated Llama
model or Gurobi.

For a network smoke test:

```bash
python scripts/download.py --out data/raw_small --max-per-split 100
python -m brickbybrick.voxel.prepare --raw data/raw_small --out data/prepared_small
python -m brickbybrick.viz.visualize --data data/prepared_small --out previews_small
```

This selects the FIRST 100 rows per split. It is category-biased and is not an
appropriate training/evaluation dataset. Tiny subsets can also have an empty
validation or training split after grouping. Run the full download for experiments.

## 2. Actual dataset schema and brick inventory

The dataset card lists 42,604 training structures and 4,785 test structures.
Several structures can share a ShapeNet `object_id`. A structure's `bricks`
string contains entries such as:

```text
2x4 (3,5,7)
```

In the authors' convention, the first dimension is the extent along **X**,
the second is the extent along **Y**, and all bricks occupy **one Z layer**.
The anchor is the stud position closest to the origin. Thus this brick fills:

```python
occupancy[0, 7, 5:9, 3:5] = 1   # [channel, z, y, x]
```

The native world is 20×20×20. These are stud-by-stud-by-brick-layer cells;
they are not isotropic physical cubes and they do not model studs or hollow
brick interiors. Keep this coordinate convention when voxelizing reconstructed
meshes later. Use the same object alignment, orientation, and scale convention;
arbitrary mesh normalization can otherwise introduce a domain mismatch.

There are **eight physical sizes** and **14 oriented classes**, as specified in
Appendix A of the paper. The class mapping is fixed across subsets and runs:

| ID | X extent × Y extent | Physical size |
|---:|---|---|
| 0 | 1×1 | 1×1 |
| 1 | 1×2 | 1×2 |
| 2 | 2×1 | 1×2 |
| 3 | 1×4 | 1×4 |
| 4 | 4×1 | 1×4 |
| 5 | 1×6 | 1×6 |
| 6 | 6×1 | 1×6 |
| 7 | 1×8 | 1×8 |
| 8 | 8×1 | 1×8 |
| 9 | 2×2 | 2×2 |
| 10 | 2×4 | 2×4 |
| 11 | 4×2 | 2×4 |
| 12 | 2×6 | 2×6 |
| 13 | 6×2 | 2×6 |

Orientation must be represented somewhere. Using only eight size classes with
no orientation output would not uniquely specify the occupied footprint. Here,
the 14-class representation avoids needing a fourth prediction head. These are
geometric footprint classes, not manufacturer part IDs, colors, or plates.

`metadata.json` records this vocabulary and observed counts for every class.
Unknown sizes are rejected rather than silently mapped to another class.

## 3. Exactly what the model receives and predicts

Each prepared sample is a compressed NumPy `.npz` archive. The loader converts
compact disk arrays to the following PyTorch tensors. `G=20` by default.

| Tensor | Per-sample shape | Loader dtype | Meaning |
|---|---|---|---|
| `input` | `[1,G,G,G]` | float32 | Binary geometry, with brick boundaries removed |
| `occupancy` | `[1,G,G,G]` | float32 | 1 if any target brick occupies the cell |
| `brick_type` | `[G,G,G]` | int64 | Oriented class of the brick owning this voxel |
| `anchor_xyz` | `[3,G,G,G]` | float32 | Absolute owning-brick anchor, channels X,Y,Z |
| `anchor_offset` | `[3,G,G,G]` | float32 | Anchor minus voxel coordinate, in grid units |
| `valid_mask` | `[G,G,G]` | bool | Target-occupied cells; use for type/anchor losses |

All spatial axes are **Z,Y,X**. Vector channels are **X,Y,Z**. A batch adds a
leading `B` dimension. For example, eight inputs have shape `[8,1,20,20,20]`.
The archive also has `instance_id` and the original numeric `bricks` list for
validation/debugging; they are not passed as network inputs.

Empty cells have `brick_type=-100`, `anchor_xyz=(-1,-1,-1)`,
`anchor_offset=(0,0,0)`, and `valid_mask=False`. Empty-cell offsets are placeholders,
not meaningful predictions. The valid brick class `0` is **not** background.

For the brick `2x4 (3,5,7)`, every one of its eight cells has class `10` and anchor
`(3,5,7)`. At voxel `(4,8,7)`, the offset is `(-1,-3,0)`. At `(3,5,7)`, it is
`(0,0,0)`. Neighboring bricks can have the same type but different anchors.

Here, "whether a brick should be there" means **whether the voxel is occupied**,
not "whether a brick starts at this voxel." Every voxel covered by a brick is
positive. All voxels belonging to a brick vote for the same anchor.

You can use `--grid 32` for a U-Net that requires dimensions divisible by 16.
This pads on the high sides of X,Y,Z; it never resizes a piece or shifts an anchor.
Native bounds are still checked against 20. Otherwise use a U-Net with two
downsampling stages: 20 → 10 → 5, followed by matching upsampling stages.

## 4. The learning objective and a batch

```python
import torch
from dataset import make_loader, dense_losses, offsets_to_absolute

torch.manual_seed(42)
loader = make_loader('data/prepared', batch_size=8, num_workers=0)
batch = next(iter(loader))
x = batch['input']

# Your 3D U-Net should return these three dense heads:
# prediction['occupancy']:     [B, 1,  G, G, G] -- logits
# prediction['brick_type']:    [B, 14, G, G, G] -- logits
# prediction['anchor_offset']: [B, 3,  G, G, G] -- real values
# prediction = model(x)
# losses = dense_losses(prediction, batch)
# losses['total'].backward()
# anchor_xyz_pred = offsets_to_absolute(prediction['anchor_offset'])
```

`example_batch.py` executes a forward/backward step with a tiny CNN to demonstrate
the interface; it is not the final U-Net or a full training script.

The supplied baseline loss is:

```
L = BCEWithLogits(occupancy_logits, target_occupancy)
  + CrossEntropy(type_logits, target_type, ignore_index=-100)
  + masked SmoothL1(predicted_anchor_offset, target_anchor_offset)
```

Anchor loss is averaged over the three coordinates of target-occupied voxels.
Type loss is also averaged only over target-occupied voxels. Occupancy loss uses
the entire grid. The equal coefficients are starting values, not tuned settings;
the implementation returns individual losses for monitoring/reweighting.
For the all-one-layer brick inventory, the Z offset is always zero; retaining
three coordinates keeps the absolute XYZ interface explicit.

If you prefer to predict absolute anchors directly, change the third head's
interpretation and compare it with `batch['anchor_xyz']` using the same mask.
Offsets are recommended here because they are local to a voxel and independent
of where the whole structure is translated. Do not accidentally compare offsets
to absolute coordinates or round predictions before computing the training loss.

**Clean occupancy is a trivial target:** without input corruption,
`input == occupancy`. This is intentional for the first partition-learning
baseline. The meaningful tasks are determining brick types and shared anchors.
Do not interpret high occupancy accuracy as evidence of learned brick assembly.

Optional training-only noise makes occupancy denoising nontrivial:

```python
loader = make_loader('data/prepared', batch_size=8,
                     drop_probability=0.02, add_probability=0.001)
```

This changes only the input; all targets remain clean. These probabilities are
illustrative, not optimized. This is synthetic corruption, not an accurate model
of errors from your pretrained image-to-3D pipeline. Later, construct paired
reconstructed-geometry/brick-layout examples or more realistic geometry corruption
to address that domain gap. The archive itself always stores clean pairs.

## 5. Multiple plausible layouts: what this baseline does

The professor's concern is real: two horizontal 2×1 bricks and two vertical 1×2
bricks can have identical occupancy. The input cannot reveal which random layout
the data generator happened to choose. Anchor labels help represent a partition
but do not make the inverse mapping unique.

The default `--layout-policy canonical` groups samples by exact native occupancy
and chooses **one whole observed layout** for each identical input. It uses a
deterministic lexicographic rule on sorted brick lists; for held-out groups with
official test references, it first restricts selection to those references.
It never averages anchors or combines voxel labels from different layouts.
It retains all original alternatives in `alternatives.jsonl` for later experiments.

This eliminates conflicting duplicate inputs in the prepared baseline. It does
not prove that the chosen layout is optimal, impose a universal canonical tiling
algorithm on unseen shapes, or make independently predicted voxel labels globally
consistent. Other valid partitions should not be judged only by agreement with
the selected reference. Evaluate reconstructed shape, valid piece footprints,
overlap, and connectivity as well as reference accuracy. Physical stability
requires separate analysis; this validator is geometric, not a physics simulator.

`--layout-policy all` retains all observed layouts with the same grouped split.
It is useful for research/debugging, but do not naively train the deterministic
three-head baseline on those conflicting labels. One later option is a minimum
loss over **complete reference layouts** for each input, or a latent-conditioned
model. A per-voxel minimum across references can mix incompatible partitions and
is not equivalent. Multi-reference training is not implemented in this package.

## 6. Train/validation/test separation

Simply splitting rows can put two brickings of the same ShapeNet object on both
sides of evaluation. We build connected groups using either:

1. the same `object_id`, or
2. identical native occupancy, even if object IDs differ.

Every connected group belongs to one split. Any group containing an official
test row is held out entirely as test. Other groups are deterministically assigned
to train or validation using a seeded hash (10% validation probability by default).
The exact fraction is approximate because groups have different sizes.

This is intentionally **not** BrickGPT's exact official split; it is a more
conservative split for geometry-conditioned training. Metadata reports how many
official training rows moved to test, the resulting counts, and ambiguous groups.
Check those counts and category balance before training. No rotations, translations,
or other augmentation are used to detect shape duplicates; grouping checks exact
grid occupancy. Near-duplicate geometries can still exist.

## 7. Correctness checks and visual inspection

```bash
python -m unittest discover -s tests -v
python -m brickbybrick.voxel.validate_data --data data/prepared
python -m brickbybrick.viz.visualize --data data/prepared --out previews --count 3
```

Tests cover orientation and axis ordering, all 14 footprints, edge coordinates,
overlap/unknown-piece rejection, malformed or truncated input, ignored background,
adjacent same-type bricks with distinct anchors, exact brick-list reconstruction,
padding, NPZ serialization, alternate layouts, transitive split leakage, stable
selection, duplicate IDs, and protection against overwriting a prepared dataset.
With PyTorch installed, an additional test checks batches, finite losses, backward
gradients, offset-to-anchor conversion, and input-only corruption.

The validator checks every saved label against its brick footprint and confirms
that original bricks can be reconstructed exactly. It checks source-object and
geometry separation, including discarded alternative references. It does not
verify friction, force balance, stud mechanics, or an assembly order.

Each visualization has:

1. input occupancy in 3D, without brick boundaries;
2. oriented type labels on the most occupied layer;
3. brick boundaries and arrows from cells to their anchor studs.

Each PNG has a matching CSV containing every occupied voxel's input value,
type, absolute anchor, and offset. `summary.json` includes sample IDs, sizes,
the displayed layer, and a few original brick records. Colors distinguish labels
or instances; they are not LEGO color annotations. Voxel drawings use logical
grid dimensions, not a physical LEGO mesh renderer.

## 8. Included examples and what was actually verified

`examples/synthetic.jsonl` contains hand-written fixtures, including the professor's
ambiguous square and a two-layer assembly. These are **not dataset objects**.

`examples/public_preview_layer0.jsonl` contains three **ground-layer excerpts**
transcribed from the public Hugging Face dataset preview. Their source IDs and
excerpt status are included. They are **not complete basket models** and should
not be used as your training dataset. The whole object strings were truncated
in the public HTML preview; only the fully visible z=0 records are included.
Their corresponding dense `.npz` files, PNGs, and CSVs are included for inspection.

The full Hugging Face binary download could not be executed in the authoring
environment because network access was blocked. NumPy preprocessing and rendering
were executed on these local examples. PyTorch was unavailable in that environment;
the PyTorch integration test is included but was skipped there. See
`TEST_RESULTS.txt` for the executed result. Run the commands in section 1 on your
machine to generate full, real dataset samples and check the torch integration.

To reproduce local demonstrations without downloading:

```bash
python -m brickbybrick.voxel.prepare --raw examples/synthetic.jsonl --out demo_synthetic --val-fraction 0
python -m brickbybrick.viz.visualize --data demo_synthetic --out demo_synthetic_images
python -m brickbybrick.voxel.example_batch --data demo_synthetic --batch-size 2

python -m brickbybrick.voxel.prepare --raw examples/public_preview_layer0.jsonl --out demo_excerpts --val-fraction 0
python -m brickbybrick.viz.visualize --data demo_excerpts --out demo_excerpt_images
```

The pre-generated copies in `examples/` use separate directories so these commands
can run unchanged. The synthetic boundary fixture at z=19 tests indexing, not
physical support; do not interpret its validation as a stability guarantee.

## Source references

- Dataset and public preview: https://huggingface.co/datasets/AvaLovelace/StableText2Brick
- Dataset card: https://huggingface.co/datasets/AvaLovelace/StableText2Brick/raw/main/README.md
- Brick representation, section 3, and inventory, Appendix A:
  https://arxiv.org/html/2505.05469v3
- Official implementation: https://github.com/AvaLovelace1/BrickGPT
- Hugging Face Parquet column selection:
  https://huggingface.co/docs/datasets/en/stream

The dataset is marked MIT in its card. Preserve attribution and consult its
source license when redistributing data. This package does not contain the full
dataset, model weights, or a ShapeNet download.

```bibtex
@inproceedings{pun2025brickgpt,
  title={Generating Physically Stable and Buildable Brick Structures from Text},
  author={Pun, Ava and Deng, Kangle and Liu, Ruixuan and Ramanan, Deva and Liu, Changliu and Zhu, Jun-Yan},
  booktitle={ICCV},
  year={2025}
}
```

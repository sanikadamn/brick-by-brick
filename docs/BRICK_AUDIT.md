# Checkpoint inference and brick geometry audit

This extension adds files only. Both your original independent-head model and
joint85 checkpoints are supported; the checkpoint selects the architecture.
No retraining, data conversion, or full-dataset evaluation is required.

## One selected dataset sample

```bash
python -m brickbybrick.viz.audit_checkpoint \
  --checkpoint "$HOME/brick_runs/joint85_c32_v1/best.pt" \
  --data /opt/dlami/nvme/brick_project/prepared_joint85 \
  --split test --index 0 \
  --out "$HOME/brick_audits/joint85_test0" --device cuda
```

`--index` is the zero-based row number in the selected split's JSONL manifest.
The report records its structure ID and file path. No test-split labels are used
to decode bricks. Default required occupancy is the input grid itself.

## Your own voxel input

```bash
python -m brickbybrick.viz.audit_checkpoint \
  --checkpoint "$HOME/brick_runs/joint85_c32_v1/best.pt" \
  --input /absolute/path/object.npy \
  --out "$HOME/brick_audits/custom_object" --device cuda
```

Input: binary `.npy` [Z,Y,X], or `.npz` with key `input` (change using
`--input-key`). Singleton leading batch/channel dimensions are accepted.
Use the same scale, alignment and voxel convention as training: 20 cells per
axis, XY in stud units, Z in single brick-height layers. Padded 32-cube inputs
are supported only when the extra region is empty. No automatic resizing,
reorientation or thresholding is performed.

The network input size defaults to the input array's size. If your checkpoint
was trained on padded 32-cube data but your supplied input is 20-cube, specify
`--model-grid 32`. Older checkpoints do not reliably record the training grid.
The actual audit always uses the native 20-cube domain.

If your NPZ contains a separate clean required geometry (e.g. noisy input with
clean `occupancy`), add `--reference-key occupancy`. This reference affects only
coverage counts, never network inference or brick selection. Without a clean
reference, missing voxels are missing relative to the supplied input, not an
unknown intended object.

Use `--precision fp32` (default), `bf16`, or `fp16`. CPU inference works with
`--device cpu`. Supply the actual weights file, not a small Git LFS pointer.
Output directories must be empty. Unknown checkpoint formats fail explicitly.

## What counts as a predicted brick?

A dense voxel model does not directly output a unique assembled brick list.
The audit therefore uses a documented, deterministic vote decoder:

1. Select voxels with predicted occupancy probability >= `--threshold` (0.5).
2. Read their predicted type and anchor. Joint85 uses its hard joint class;
   original-model offsets are rounded to integers, ties to even.
3. Reject votes whose brick is out of bounds or does not contain the voting
   voxel. Write each rejected vote and its reason to `invalid_votes.jsonl`.
4. Group valid votes by **(oriented type, anchor X,Y,Z)**. Every unique group
   is one candidate brick. A different type at the same anchor remains a
   different candidate and can be flagged as overlapping.
5. Keep candidates with at least `--min-votes` votes (default 1).

No nonmaximum suppression, overlap repair, greedy tiling, filling, or ground-truth
brick selection is applied. Conflicting candidates are intentionally retained.
The accepted list is what gets audited. It is NOT a globally optimized final
assembly. Default min-votes=1 exposes all valid candidate conflicts. Larger values
may remove spurious bricks but can increase holes and suppress 1x1 pieces.
Report threshold and min-votes when comparing experiments.

Each list entry includes a stable per-audit brick ID, oriented type, footprint,
anchor, vote count, fraction of footprint cells voting for it, and mean occupancy
probability of its voters. This last value is not a joint assignment confidence.
A whole brick is rasterized even if some of its cells did not vote for it; this
is why assembled occupancy differs from the thresholded occupancy head.

## Requested outputs

| Requested quantity | Report key / file | Definition |
|---|---|---|
| Bricks that overlap | `overlapping_brick_count` | Distinct accepted bricks involved in any volume overlap |
| Pairwise collisions | `overlapping_pair_count` | Distinct pairs sharing at least one voxel |
| Overlap volume | `overlap_voxel_count` | Cells covered by two or more bricks |
| Missing required voxels | `missing_required_voxels` | Reference=1 and decoded-brick coverage=0 |
| Element-wise brick list | `bricks.json`, `bricks.csv`, `bricks.txt` | Every accepted brick with type and anchor |
| Parts totals | `parts_inventory.json` | Counts by physical size, combining rotated orientations |
| Empty design space | `empty_voxels_in_brick_bounding_box` | Uncovered cells inside the accepted assembly's bounding box |
| Enclosed empty spaces | `enclosed_cavity_count`, `enclosed_cavity_voxels` | Six-neighbour empty regions without a path to the domain boundary |

These are different notions of empty space. An intentional hollow cavity is not
necessarily an error. Only comparison with the required occupancy establishes a
missing-cell error. The report also includes total empty domain volume and extra
assembled voxels outside the reference. An entirely empty assembly has no brick
bounding box; its bounding-box empty count is defined as zero, while required
missing cells are still counted.

`excess_occupancy_count` sums max(coverage-1,0), so triple occupancy contributes
two, whereas `overlap_voxel_count` contributes one for that cell.

## Connectivity

Nodes are accepted bricks. A stud-contact edge exists only when bricks occupy
adjacent Z layers and share at least one XY stud cell. Side-by-side/corner contact
does not count. The report includes edges and shared stud counts, connected
components, isolated bricks, and bricks with no graph path to any z=0 brick.

A baseplate is assumed beneath z=0 for the reachability statistic, but different
components are not merged through a virtual common baseplate. Two separate grounded
assemblies can therefore both reach the baseplate and still be disconnected.

This is geometric stud connectivity, not a force-balance, clutch/friction, or
assembly-order calculation. Connected models may still be unstable. If overlaps
exist, `connectivity_on_overlap_free_geometry` is false; those components describe
an invalid candidate assembly and must not be treated as a buildability result.

## Files written

- `report.json`: counts, decoder settings, IDs of overlapping bricks, overlap pairs,
  stud edges/components, cavity sizes/bounds, checkpoint and input provenance.
- `bricks.json`, `bricks.csv`, `bricks.txt`: one record per decoded brick.
- `parts_inventory.json`: physical brick-size quantities.
- `invalid_votes.jsonl`: rejected votes; nothing is silently snapped into bounds.
- `audit_arrays.npz`: reference, integer coverage counts, missing/extra/overlap,
  bounding-box-empty and cavity masks, empty-component labels. All spatial axes ZYX.
- `missing_voxels.csv`, `overlap_voxels.csv`, `extra_voxels.csv`,
  `bbox_empty_voxels.csv`, `cavity_voxels.csv`: explicit XYZ cell coordinates.
- `raw_prediction.npz`: input, reference and dense outputs before brick decoding.
- `audit_slice.png`: one layer showing required/assembled occupancy, coverage
  multiplicity and defects; this is a slice, not a complete 3D display. `--no-plot`
  disables it. Full volumes and all coordinates are saved independently.

## Audit previous evaluation predictions without running the GPU

Your earlier evaluator already saved suitable prediction archives:

```bash
python -m brickbybrick.viz.audit_checkpoint \
  --saved-prediction /path/to/evaluation/predictions/sample_00.npz \
  --out "$HOME/brick_audits/saved_sample0"
```

This route needs only NumPy and Matplotlib, not torch. It audits the saved outputs
as-is; it does not reload or rerun a checkpoint. It can also consume the newly
written `raw_prediction.npz` to compare thresholds/min-votes consistently.

## Bash wrapper

```bash
CHECKPOINT="$HOME/brick_runs/joint85_c32_v1/best.pt" \
DATA_DIR=/opt/dlami/nvme/brick_project/prepared_joint85 \
SPLIT=test SAMPLE_INDEX=0 \
AUDIT_OUT="$HOME/brick_audits/joint85_test0" \
bash scripts/audit_model.sh
```

Alternatively set `VOXEL_INPUT=/path/object.npy`. Optional variables: `THRESHOLD`,
`MIN_VOTES`, `REFERENCE_KEY`, `MODEL_GRID`, `DEVICE`, `PRECISION`, `PYTHON_BIN`.
There is no W&B upload in this audit script; results are saved locally.

## Tests and limits of verification

`python -m unittest discover -s tests -p test_brick_audit.py -v`

Eleven NumPy tests passed: exact brick reconstruction/deduplication, overlap
counts (including triple coverage), missing/extra cells, side/corner contacts,
baseplate reachability, enclosed/open cavities, empty assembly, invalid anchors,
vote filtering, same-anchor conflicts and native-domain bounds.

The audit also ran on a saved prediction NPZ from your supplied baseline results;
its outputs are included in `examples/audit_existing_prediction`. This is an audit
of saved baseline predictions, not a newly trained model or a fresh checkpoint
inference. PyTorch is unavailable here, so actual checkpoint inference/GPU execution
has not been verified in this environment.

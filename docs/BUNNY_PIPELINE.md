# Stanford bunny experiment

The direct branch runs the trained model on a voxelization of the Stanford bunny.
The image branch renders eight views of that same repaired mesh, estimates depth
and cameras with VGGT, reconstructs a solid, and then uses the same brick model.
Rendered images are a controlled experiment, not evidence of performance on real
photographs. No image style transfer is used or needed in either branch.

## Local setup

Run from the repository root. The experiment uses Python 3.11, an isolated
`.venv-bunny`, and Blender installed on the system. Artifacts and environments are
ignored by Git. Exact installed Python versions are recorded in
`artifacts/bunny/environment.txt`.

```bash
uv venv --python 3.11 .venv-bunny
uv pip install --python .venv-bunny/bin/python -r requirements-bunny.txt
source .venv-bunny/bin/activate
```

For images without alpha or supplied masks, also install `rembg[cpu]`.
The synthetic RGBA views already provide exact masks.

## Inputs and provenance

- Mesh: Stanford University Computer Graphics Laboratory,
  <https://graphics.stanford.edu/data/3Dscanrep/>.
  Archive: <https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz>;
  member: `bunny/reconstruction/bun_zipper.ply`.
- The source mesh has underside holes. `voxelize_mesh.py --repair` uses MeshFix
  on a copy, then requires watertightness. This changes the source geometry;
  watertightness is not proof of exact preservation or absence of intersections.
- The source is Y-up; `--up y` rotates it to Z-up. Uniform scale and anisotropic
  brick cells use the existing `fit_and_voxelize` convention (7.8/7.8/9.6 mm).
- Brick checkpoint: `brick_runs/brick_unet_v1/best.pt`, recovered with Git LFS.
  The checked-in file is a pointer because the repository lacks its LFS filter
  attribute. For this experiment the actual object is copied to
  `artifacts/bunny/checkpoints/best.pt`, preserving the tracked pointer.
  SHA256: `70ef938728b08893faa31066f22bf11d0ae6cefc63182d964ecb5a22d5291809`.
  Checkpoint epoch: 6; original three-head U-Net, base channels 48, two blocks.
- VGGT code is pinned in `requirements-bunny.txt`.
  Weights: `facebook/VGGT-1B`, revision
  `860abec7937da0a4c03c41d3c269c366e82abdf9`.

Fetch the brick checkpoint with:

```bash
git lfs fetch --include='brick_runs/brick_unet_v1/best.pt' origin HEAD
mkdir -p artifacts/bunny/checkpoints
cp .git/lfs/objects/70/ef/70ef938728b08893faa31066f22bf11d0ae6cefc63182d964ecb5a22d5291809 artifacts/bunny/checkpoints/best.pt
```

## Direct branch

Commands require fresh output directories; choose different names for a rerun.
The source PLY has been extracted into `artifacts/bunny/source`.
To download and extract it on another machine:

```bash
mkdir -p artifacts/bunny/source
curl -L --fail -o artifacts/bunny/source/bunny.tar.gz https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz
python - <<'PY'
import tarfile
from pathlib import Path
root = Path('artifacts/bunny/source')
with tarfile.open(root / 'bunny.tar.gz') as archive:
    source = archive.extractfile('bunny/reconstruction/bun_zipper.ply')
    (root / 'bun_zipper.ply').write_bytes(source.read())
PY
```

```bash
python -m brickbybrick.reconstruct.voxelize_mesh --mesh artifacts/bunny/source/bun_zipper.ply \
  --up y --repair --out artifacts/bunny/direct
python -m brickbybrick.viz.audit_checkpoint --input artifacts/bunny/direct/voxels.npz \
  --checkpoint artifacts/bunny/checkpoints/best.pt \
  --out artifacts/bunny/direct_audit --device cpu --threads 4
python -m brickbybrick.common.shrink_bricks --audit-dir artifacts/bunny/direct_audit \
  --out artifacts/bunny/direct_repaired
python -m brickbybrick.reconstruct.render artifacts/bunny/direct_repaired/bricks.json \
  --out artifacts/bunny/direct_repaired/assembly.svg --azimuth=-65 --elevation=16
python scripts/plot_bunny_pipeline.py --root artifacts/bunny --branch direct
```

Measured on 2026-12-02, without retraining or tuning on the bunny:

| Metric | Raw decoded votes | Greedy overlap repair |
|---|---:|---:|
| Bricks | 665 | 457 |
| Bricks participating in overlaps | 623 | 0 |
| Overlapped cells | 1,214 | 0 |
| Covered target cells / 1,303 | 1,289 | 1,288 |
| Missing target cells | 14 | 15 |
| Extra cells outside target | 270 | 244 |
| Stud-connected components | 11* | 42 |
| Bricks without path to baseplate | 13* | 58 |

`*` Contact counts on overlapping geometry do not describe a valid assembly.
Repaired target coverage is 98.85%, but occupancy IoU is only 83.26% because
extra cells also count. The output is **not buildable as one connected model**.
Repair is the existing greedy shrinking algorithm, not an optimized packing or
stability solver. Colors in the preview distinguish pieces and are not predicted.
The voxelized input already has two 6-neighbor components (1,300 and 3 cells).
An exactly covered, fully connected assembly would therefore require changing
the occupancy or introducing supports that are outside the target.

## Image/VGGT branch

To fetch weights into the local directory used below:

```bash
hf download facebook/VGGT-1B config.json model.safetensors \
  --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 \
  --local-dir artifacts/bunny/vggt_weights
```

The safetensors SHA256 is
`f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`.

```bash
blender -b --python scripts/render_bunny_views.py -- \
  --mesh artifacts/bunny/direct/object.ply --out artifacts/bunny/views8 --views 8
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 \
python -m brickbybrick.reconstruct.object --images artifacts/bunny/views8 \
  --checkpoint artifacts/bunny/vggt_weights --device mps \
  --save-geometry artifacts/bunny/vggt_geometry.npz --out artifacts/bunny/vggt
python -m brickbybrick.viz.audit_checkpoint --input artifacts/bunny/vggt/voxels.npz \
  --checkpoint artifacts/bunny/checkpoints/best.pt \
  --out artifacts/bunny/vggt_audit --device cpu --threads 4
python -m brickbybrick.common.shrink_bricks --audit-dir artifacts/bunny/vggt_audit \
  --out artifacts/bunny/vggt_repaired
python scripts/plot_bunny_pipeline.py --root artifacts/bunny --branch vggt
```

`--device mps` is an added Apple Silicon option; CUDA and CPU remain available.
The raw geometry archive saves predicted depths, confidences, extrinsics,
intrinsics, masks, and image paths before meshing so meshing failures do not lose
the expensive neural inference result. The reconstruction algorithm is the
existing silhouette/depth carving plus marching cubes, not a VGGT mesh head.
The rendered first camera establishes the same X heading as the direct branch;
the orbit's average camera-up is vertical. Predicted camera errors can still
produce alignment errors. Independently fitted voxel grids are not necessarily
in exact correspondence without geometric registration.

## Verification

The full image branch was also executed successfully on Apple Silicon (32 GB
unified memory), with VGGT on MPS and the U-Net on CPU. VGGT loading/inference took
15.05 seconds; carving, meshing, and voxelization took 20.10 seconds. The timed
reconstruction command took 36.55 seconds overall, excluding the one-time model
download. The process reported an 18.29 GB peak memory footprint and zero swaps.
The initial attempt used a high-memory watermark below PyTorch's default low
watermark and failed before inference; setting both ratios as above resolved it.

The mesh is watertight, has 67,736 triangles, and yields 1,529 occupied model cells.
The raw predictions produced 853 brick candidates, with 811 participating in
overlaps. Greedy repair produced 531 nonoverlapping bricks, missing 13 target
cells and adding 326 cells outside the target. Coverage is 99.15%, occupancy IoU
is 81.73%, and there are 39 stud-connected components, with 55 bricks lacking a
path to the baseplate. This completes the computational pipeline but does not
produce a buildable assembly.

Direct and reconstructed voxel occupancy have 64.36% IoU under their independent
normalizations, without registration. This conflates shape, camera alignment,
and bounding-box/scale differences; it is not a registration-corrected measure
of VGGT reconstruction accuracy.

Saved visualizations and geometry (relative to the repository):

- `artifacts/bunny/direct_pipeline.png`: direct mesh, voxels, repaired bricks.
- `artifacts/bunny/vggt_pipeline.png`: reconstructed mesh, voxels, repaired bricks.
- `artifacts/bunny/input_views.png`: eight input images.
- `artifacts/bunny/direct_repaired/assembly.svg`: direct branch brick rendering.
  Uses the comparison PNG's viewing direction (-65 degrees azimuth, 16 elevation).
  The previous 33/24-degree view is preserved as `assembly_original_view.svg`.
- `artifacts/bunny/direct_repaired/assembly_matplotlib.png`: multicolored bricks with studs,
  millimeter axes, orthographic projection, and the reference-like -55/28-degree
  camera. Reproduce with `python scripts/plot_brick_assembly.py
  artifacts/bunny/direct_repaired/bricks.json --out
  artifacts/bunny/direct_repaired/assembly_matplotlib.png`.
  The image retains Matplotlib's axes/projection but uses `scripts/depth_render.py`
  for per-pixel visibility: large brick faces must not paint over their own studs.
  There are 329 exposed stud locations; 1,203 covered locations are omitted.
  Two depth-buffer regression tests verify submission-order independence and
  intersecting faces whose visibility changes across the image.
- `artifacts/bunny/vggt_repaired/assembly.svg`: image branch brick rendering.
- `artifacts/bunny/vggt/object.ply`: fitted reconstructed mesh.
- `artifacts/bunny/vggt_points_native.ply`: 302,327 confidence-filtered foreground
  points, in VGGT's native coordinate frame (not the fitted mesh frame).
- `artifacts/bunny/summary.json`: branch metrics and reconstruction provenance.

Reconstruction tests including the added mesh CLI regression (3), brick audit
tests (11), and shrink tests (12)
passed in this environment. The real checkpoint SHA256 was verified against its
LFS object ID. The direct branch was executed with CPU inference, and its mesh,
voxel grid, predictions, audit, repaired brick list, SVG, and PNG were saved.

# Direct mesh to joint-model bricks

This optional workflow prepares a mesh, runs one or more joint85 checkpoints,
audits decoded bricks, repairs overlaps, and renders a three-stage PNG and an SVG.
Existing training and evaluation commands are unchanged. No VGGT inference is used.

Use Python 3.11+ in a separate environment:

```bash
python3.11 -m venv .venv-bunny
source .venv-bunny/bin/activate
pip install -r requirements-direct.txt

python -m brickbybrick.reconstruct.voxelize_mesh --mesh /path/to/bun_zipper.ply --up y --repair \
  --out artifacts/bunny/direct

python scripts/run_joint_bunny.py \
  /path/to/joint85_c32_v1/best.pt \
  /path/to/joint85_c32_wd1e3/best.pt \
  /path/to/joint85_c32_wd1e2/best.pt \
  --input-dir artifacts/bunny/direct \
  --out artifacts/bunny/joint_comparison
```

Supply actual checkpoint files, not Git LFS pointers. The Stanford bunny source is
available at https://graphics.stanford.edu/data/3Dscanrep/ (Stanford University
Computer Graphics Laboratory). Other meshes should use the appropriate `--up`
axis; mesh repair changes geometry and is optional. Output directories must be new.

The runner copies `object.ply` and `voxels.npz` from the supplied input directory
into each result, so outputs do not depend on local symlinks. Input paths are
resolved relative to the caller's working directory. The prepared voxel contract
is `[1,20,20,20]`, ZYX order, with 7.8/7.8/9.6 mm XYZ cells. `--model-grid 32`
optionally pads inference inputs for checkpoints trained with that convention;
the default is 20. Inference uses CPU, four threads, fp32, threshold 0.5.

Each checkpoint produces:

- `direct_pipeline.png`: mesh, voxels, and repaired predicted brick cuboids.
- `direct_repaired/assembly.svg`: colored assembly with exposed studs.
- `direct_audit/`: raw predictions, decoded bricks, and geometry audit.
- `direct_repaired/`: repaired brick list, inventory, and repair audit.

`summary.json` records checkpoint hashes, input path, raw/repaired statistics,
and inference/audit/repair wall time (including subprocess imports and diagnostic
plots, excluding final visualization). Colors are decorative, not predicted.
Overlap repair does not guarantee connectedness, stability, or buildability.

Validation: joint model/launch, brick audit, overlap repair, and reconstruction
unit tests; all three real joint checkpoints were also run on the same bunny input.

Preferred model for subsequent runs: **joint85_c32_wd1e2**, selected by the user.
`image_to_lego.py` already selects this run by default for Joint85.

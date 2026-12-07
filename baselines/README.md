# Non-learned packing baselines

Everything for the baselines lives in this folder. Commands run from the repository root.

Dataset-wide comparison of voxel-to-brick packers. Every method gets the same clean 20^3
occupancy grid (the union of the reference bricks) and is audited with `brick_audit.audit_bricks`.

| Method | What it is |
|---|---|
| `reference` | The StableText2Brick layout itself |
| `greedy` | `greedy_bricks.pack_bricks`: largest-first, per layer |
| `brickgpt_greedy` | Official BrickGPT packer, greedy initialisation only |
| `brickgpt_connectivity` | Official BrickGPT packer with connectivity delete-and-rebuild |
| `joint85_raw` | Joint85 votes, no repair |
| `joint85_repaired` | Joint85 followed by `shrink_bricks` |

The BrickGPT packer is the algorithm that produced the StableText2Brick reference layouts
(BrickGPT, arXiv 2505.05469, Sec. 3 and Appendix A). `third_party/mesh2brick` is the official
code, vendored unchanged apart from one optional import; see `third_party/mesh2brick/VENDORED.txt`.
`brickgpt.py` adapts it to this project's `[Z,Y,X]` grids and brick dictionaries.

## Run

```bash
pip install -r baselines/requirements.txt
python download.py --out data/raw
python prepare.py --raw data/raw --out data/prepared
python baselines/tests/test_brickgpt.py
python baselines/evaluate_packers.py --data data/prepared --split val \
    --checkpoint artifacts/bunny/joint_checkpoints/joint85_c32_wd1e3/best.pt \
    --workers 10 --out artifacts/packer_baselines/val_joint85_c32_wd1e3
```

Use `--methods reference greedy brickgpt_greedy brickgpt_connectivity` to skip the learned model,
and `--split test` for the test split. One structure from an NPZ:
`python baselines/brickgpt.py --input voxels.npz --out bricks.json --stage connectivity`.

## Results

StableText2Brick revision `fd4c7b12cf925325665b7d1117615a18f1296b7a`, `prepare.py` defaults
(canonical layout, seed 42, val fraction 0.1): 26,947 train / 3,011 val / 3,512 test structures.
BrickGPT seed 42. Joint85 checkpoint `joint85_c32_wd1e3`, which reproduces the paper's Table 1.
Grounded = every brick has a stud path to the bottom layer.

Validation, 3,011 structures:

| Method | Gaps | Overlap bricks | Bricks/structure | Single component | Grounded |
|---|---:|---:|---:|---:|---:|
| reference | 0 | 0 | 110.4 | 89.3% | 100.0% |
| greedy | 0 | 0 | 99.5 | 21.9% | 36.7% |
| brickgpt_greedy | 0 | 0 | 109.8 | 62.2% | 73.1% |
| brickgpt_connectivity | 0 | 0 | 110.1 | 85.8% | 93.8% |
| joint85_raw | 94 | 410,862 | 170.0 | bricks intersect | bricks intersect |
| joint85_repaired | 8,065 | 0 | 122.9 | 32.6% | 39.2% |

Test, 3,512 structures:

| Method | Gaps | Overlap bricks | Bricks/structure | Single component | Grounded |
|---|---:|---:|---:|---:|---:|
| reference | 0 | 0 | 111.5 | 89.7% | 100.0% |
| greedy | 0 | 0 | 99.8 | 22.0% | 35.5% |
| brickgpt_greedy | 0 | 0 | 110.9 | 63.2% | 74.7% |
| brickgpt_connectivity | 0 | 0 | 111.3 | 86.0% | 94.1% |
| joint85_raw | 83 | 489,621 | 172.7 | bricks intersect | bricks intersect |
| joint85_repaired | 9,630 | 0 | 124.3 | 31.9% | 38.2% |

With checkpoint `joint85_c32_wd1e2` (used for the DTU image examples) the repaired model reaches
51.1% grounded with 9,608 gaps on validation and 50.0% with 11,554 gaps on test.

Each run writes `per_structure.csv` and `summary.json`; the four `summary.json` files behind
these tables are in `results/`.

## Not done

- The physics stability stage of BrickGPT's algorithm (`--stage full`). It needs a Gurobi licence
  without the size limit of the pip trial licence ("Model too large for size-limited license").
- Independent U-Net and DETR rows.
- Timings in the output files were taken with 10 parallel workers and are indicative only.

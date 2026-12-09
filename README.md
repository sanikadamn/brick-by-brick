<p align="center">
  <img src="docs/assets/bunny_lego_orbit.gif" width="480" alt="Stanford bunny assembled from LEGO bricks while the camera orbits from behind to the front">
  <br>
  <em>The Stanford bunny reconstructed by our <strong>Joint85</strong> model (the joint dense U-Net that predicts occupancy, oriented brick type, and owning-brick anchor in one pass), then audit-repaired and replayed in grounded build order as real-scale LEGO bricks. Brick shade encodes footprint, from 1×1 (lightest) to 2×6 (darkest), in legend order.</em>
  <br>
  <a href="https://sanikadamn.github.io/brick-by-brick/">Interactive version on the project page</a>
</p>

# Brick by Brick

Turn a voxel shape into a buildable LEGO-brick layout. A dense U-Net (**Joint85**) predicts occupancy, oriented brick type, and owning-brick anchor per voxel in one pass; a constraint-aware **structural loss** then trains that layout to be physically buildable (no overlaps, full cover, connected, stable).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements/base.txt
python -m pip install -e .
```

## Data

```bash
python scripts/download.py --out data/raw
python -m brickbybrick.voxel.prepare --raw data/raw --out data/prepared
```

## Experiments

```bash
# Joint85: the main model
python -m brickbybrick.joint.train --data data/prepared --run-dir runs/joint

# Structural loss: fine-tune Joint85 for buildability (the contribution)
python -m brickbybrick.structural.train --data data/prepared \
    --init-from runs/joint/best.pt --run-dir runs/structural --augment-xy

# Evaluate a checkpoint
python -m brickbybrick.joint.evaluate --checkpoint runs/structural/best.pt \
    --data data/prepared --split test

# Compare against the non-learned packers (greedy, BrickGPT)
python -m baselines.evaluate_packers --data data/prepared --split test \
    --checkpoint runs/structural/best.pt
```

## Tests

```bash
python -m unittest discover -s tests
```

Package layout, dataset schema, and design notes live in [`docs/`](docs/).

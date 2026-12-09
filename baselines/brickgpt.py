"""BrickGPT's shape-to-brick algorithm as a non-learned baseline.

Runs the official implementation (baselines/third_party/mesh2brick, MIT, unmodified algorithm)
on a binary [Z,Y,X] occupancy grid and returns bricks in this project's format.
This is the algorithm that produced the StableText2Brick reference layouts.

Stages of the official algorithm:
  greedy        Layer-by-layer greedy fill with support-aware priorities.
  connectivity  greedy, then delete-and-rebuild around bricks that separate
                stud-connected components. Needs no solver.
  full          connectivity, then delete-and-rebuild around the least stable brick,
                scored by the physics analysis. Needs a Gurobi licence large enough
                for the structure; the pip trial licence is size-limited.

Every stage covers each occupied voxel exactly once. Layouts depend on `seed`.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root: core.py and the other project modules
sys.path.insert(0, str(HERE / 'third_party' / 'mesh2brick'))

from brickbybrick.core import TYPE_TO_ID  # noqa: E402

STAGES = ('greedy', 'connectivity', 'full')


def _grid(occupancy):
    occ = np.asarray(occupancy)
    while occ.ndim > 3 and occ.shape[0] == 1:
        occ = occ[0]
    if occ.ndim != 3 or not np.isin(occ, [0, 1]).all():
        raise ValueError('Expected binary occupancy in [Z,Y,X] order')
    return occ.astype(bool)


def pack_brickgpt(occupancy, stage='connectivity', seed=42, max_failures=10):
    """Return (bricks, info). `info` reports stud components reached and the lower bound."""
    if stage not in STAGES:
        raise ValueError(f'stage must be one of {STAGES}')
    from mesh2brick.voxel2brick import Voxel2Brick  # needs gurobipy importable, not licensed
    import networkx as nx

    occ = _grid(occupancy)
    if not occ.any():
        return [], dict(stage=stage, stud_components=0, min_components_possible=0)
    # Upstream indexes [x,y,z]; a brick's h runs along x and its w along y.
    solver = Voxel2Brick(occ.transpose(2, 1, 0),
                         max_failures=0 if stage == 'greedy' else max_failures, seed=seed)
    if stage != 'full':
        # All-zero scores make upstream's stability loop exit before its first step.
        solver.bricks.stability_score = lambda: np.zeros(1)
    with contextlib.redirect_stdout(io.StringIO()):
        placed = solver()
    placed = sorted(placed, key=lambda b: (b.z, b.y, b.x))
    bricks = [dict(id=i, type_id=TYPE_TO_ID[(b.h, b.w)], size_x=b.h, size_y=b.w, size_z=1,
                   anchor_x=b.x, anchor_y=b.y, anchor_z=b.z) for i, b in enumerate(placed)]
    info = dict(stage=stage, seed=seed, stud_components=solver.bricks.n_components(),
                min_components_possible=nx.number_connected_components(solver.bricks.neighbor_graph))
    return bricks, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True, help='NPZ with an `input` occupancy array')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, default='connectivity')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with np.load(args.input) as data:
        bricks, info = pack_brickgpt(data['input'], args.stage, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bricks, indent=2))
    print(f'Saved {len(bricks)} bricks to {args.out} | {info}')

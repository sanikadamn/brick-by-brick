"""Enhancements on top of BrickGPT's voxel-to-brick packer (no learning, no solver).

All methods start from the official implementation in third_party/mesh2brick and cover
every occupied voxel exactly once. They differ in how hard they search for a layout in
which every brick has a stud path to the bottom layer.

  budget     Official connectivity stage with a larger failure budget, so that upstream's
             neighbourhood widening (k-ring = failures // 10 + 1) is actually reached.
  restarts   Official connectivity stage with several seeds; keep the best layout.
  repair     Official connectivity stage, then grounding-aware delete-and-rebuild:
             seams next to ungrounded components are targeted first, rebuilt bricks prefer
             bridging an ungrounded component to a grounded one, the rebuilt region grows
             after repeated failures, and moves that do not worsen the score are kept.
  restarts_repair  repair applied to every restart; keep the best layout.

Layouts are ranked by (ungrounded bricks, stud components, brick count), lower is better.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / 'third_party' / 'mesh2brick'))

from baselines.brickgpt import _grid  # noqa: E402
from brickbybrick.core import TYPE_TO_ID  # noqa: E402

METHODS = ('budget', 'restarts', 'repair', 'restarts_repair')


def _run_upstream(occ, seed, max_failures):
    from mesh2brick.voxel2brick import Voxel2Brick
    solver = Voxel2Brick(occ.transpose(2, 1, 0), max_failures=max_failures, seed=seed)
    solver.bricks.stability_score = lambda: np.zeros(1)  # skip the physics stage, as in brickgpt.py
    with contextlib.redirect_stdout(io.StringIO()):
        solver()
    return solver


def _grounded_components(structure):
    return {index + 1 for index, comp in enumerate(structure.connected_components())
            if any(structure.bricks[node].z == 0 for node in comp)}


def score(structure):
    """(ungrounded bricks, stud components, brick count); lower is better."""
    comps = structure.connected_components()
    ungrounded = sum(len(comp) for comp in comps
                     if not any(structure.bricks[node].z == 0 for node in comp))
    return ungrounded, len(comps), len(structure.bricks)


def _to_bricks(structure):
    placed = sorted(structure.bricks.values(), key=lambda b: (b.z, b.y, b.x))
    return [dict(id=i, type_id=TYPE_TO_ID[(b.h, b.w)], size_x=b.h, size_y=b.w, size_z=1,
                 anchor_x=b.x, anchor_y=b.y, anchor_z=b.z) for i, b in enumerate(placed)]


def grounding_repair(solver, rng, max_failures=30, max_ring=3):
    """Delete-and-rebuild aimed at ungrounded components. Mutates solver.bricks in place."""
    import networkx as nx
    structure = solver.bricks
    floor = nx.number_connected_components(structure.neighbor_graph)
    best = score(structure)[:2]
    failures = 0
    steps = 0
    while failures < max_failures and (best[0] > 0 or best[1] > floor):
        steps += 1
        node_component = structure.node2component()
        grounded = _grounded_components(structure)
        candidates, weights = [], []
        for node in structure.bricks:
            own = node_component[node]
            others = {node_component[m] for m in structure.neighbor_graph.neighbors(node)} - {own}
            if not others:
                continue
            touches_ungrounded = own not in grounded or bool(others - grounded)
            if best[0] > 0 and not touches_ungrounded:
                continue  # while anything floats, only work on seams of floating components
            candidates.append(node)
            weights.append(len(others))
        if not candidates:
            break
        weights = np.asarray(weights, dtype=float)
        seam = candidates[int(rng.choice(len(candidates), p=weights / weights.sum()))]
        ring = min(1 + failures // 6, max_ring)
        region_nodes = nx.single_source_shortest_path(structure.neighbor_graph, seam, cutoff=ring)
        region = np.zeros_like(solver.voxels)
        for node in region_nodes:
            region[structure.bricks[node].slice] = True
        removed = structure.remove_voxel_subset(region)

        labels = structure.component_labels()
        grounded_now = _grounded_components(structure)

        def priority(brick):
            touched = set()
            if brick.z > 0:
                touched |= set(np.unique(labels[*brick.slice_2d, brick.z - 1])) - {0}
            if brick.z < solver.max_z - 1:
                touched |= set(np.unique(labels[*brick.slice_2d, brick.z + 1])) - {0}
            bridges = bool(touched & grounded_now) and bool(touched - grounded_now)
            return -int(bridges), -len(touched), -brick.area, rng.uniform()

        solver._brickify_voxels_greedy(region, priority, reverse_layer_order=bool(rng.uniform() > 0.5))
        new = score(structure)[:2]
        if new < best:
            best, failures = new, 0
        elif new == best:
            failures += 1  # sideways move: keep the new tiling, it may unlock a later fix
        else:
            structure.remove_voxel_subset(region)
            structure.add_bricks(removed)
            failures += 1
    return steps


def pack_enhanced(occupancy, method='restarts_repair', seed=42, restarts=8, budget=50,
                  repair_failures=30):
    """Return (bricks, info) for one binary [Z,Y,X] occupancy grid."""
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    occ = _grid(occupancy)
    if not occ.any():
        return [], dict(method=method, runs=0)
    if method == 'budget':
        solver = _run_upstream(occ, seed, budget)
        return _to_bricks(solver.bricks), dict(method=method, runs=1, score=score(solver.bricks))
    seeds = [seed] if method == 'repair' else [seed + i for i in range(restarts)]
    best_solver, best_score, runs = None, None, 0
    for current in seeds:
        solver = _run_upstream(occ, current, 10)
        if method != 'restarts':
            grounding_repair(solver, np.random.default_rng(current + 10_000), repair_failures)
        runs += 1
        current_score = score(solver.bricks)
        if best_score is None or current_score < best_score:
            best_solver, best_score = solver, current_score
        if best_score[0] == 0 and best_score[1] == 1:
            break  # nothing left to gain from more restarts
    return _to_bricks(best_solver.bricks), dict(method=method, runs=runs, score=best_score)

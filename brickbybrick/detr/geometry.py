"""NumPy/SciPy helpers shared by DETR data, inference and tests."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from brickbybrick.core import FOOTPRINTS, TYPE_TO_ID, encode
from brickbybrick.common.brick_audit import voxel_grid

VERSION = 'brick_detr_v1'
NO_OBJECT = len(FOOTPRINTS)


def target_from_arrays(arrays):
    """Recover a SET of bricks from existing archives, checking occupancy exactly."""
    required = voxel_grid(arrays['occupancy'])[:20, :20, :20]
    if 'bricks' in arrays:
        raw = np.asarray(arrays['bricks'])
    else:
        types = np.asarray(arrays['brick_type'])[:20, :20, :20]
        anchors = np.asarray(arrays['anchor_xyz'])[:, :20, :20, :20]
        records = set()
        for z, y, x in np.argwhere(required):
            tid = types[z, y, x]
            if not np.isfinite(tid) or tid != int(tid) or not 0 <= tid < NO_OBJECT:
                raise ValueError('Invalid target type')
            xyz = anchors[:, z, y, x]
            if not np.isfinite(xyz).all() or not np.equal(xyz, np.rint(xyz)).all():
                raise ValueError('Invalid target anchor')
            records.add((*FOOTPRINTS[int(tid)], *map(int, xyz)))
        raw = np.array(sorted(records), dtype=np.int64).reshape(-1, 5)
    if raw.ndim != 2 or raw.shape[1] != 5 or not np.isfinite(raw).all() or not np.equal(raw, np.rint(raw)).all():
        raise ValueError('Expected integer brick tuples [N,5]: size_x,size_y,x,y,z')
    raw = raw.astype(np.int64)
    if len(raw):
        rebuilt = encode([tuple(map(int, r)) for r in raw])['occupancy'][0].astype(bool)
    else:
        rebuilt = np.zeros_like(required)
    if not np.array_equal(required, rebuilt):
        raise ValueError('Brick list does not reconstruct required occupancy')
    types = np.array([TYPE_TO_ID[tuple(r[:2])] for r in raw], dtype=np.int64)
    return raw, types, raw[:, 2:].copy()


def transform_xy(grid, bricks, rotations=0, flip_x=False):
    """Exact grid/brick transform; preserve the vertical axis and brick types."""
    grid = np.asarray(grid).copy()
    bricks = np.asarray(bricks, dtype=np.int64).reshape(-1, 5).copy()
    for _ in range(rotations % 4):
        grid = np.rot90(grid, axes=(-2, -1))
        sx, sy, x, y, z = bricks.T.copy()
        bricks = np.stack([sy, sx, y, 20 - x - sx, z], axis=1)
    if flip_x:
        grid = np.flip(grid, axis=-1)
        bricks[:, 2] = 20 - bricks[:, 2] - bricks[:, 0]
    return np.ascontiguousarray(grid), bricks


def match_cost(cost):
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or not np.isfinite(cost).all():
        raise ValueError('Matching cost must be finite [queries,targets]')
    if cost.shape[0] < cost.shape[1]:
        raise ValueError('More target bricks than queries; increase --num-queries')
    return linear_sum_assignment(cost)


def softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite prediction logits')
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def decode_queries(type_logits, anchor_logits, threshold=.5):
    """Keep raw query instances, including duplicates/collisions; no NMS/repair.

    Class must beat no-object and have probability >= threshold. Coordinate
    distributions are conditioned on selected type so boxes always fit the grid.
    """
    if not 0 <= threshold <= 1:
        raise ValueError('threshold must be in [0,1]')
    probs = softmax(type_logits)
    anchor_logits = np.asarray(anchor_logits)
    if probs.ndim != 2 or probs.shape[1] != 15 or anchor_logits.shape != (len(probs), 3, 20):
        raise ValueError('Expected type [Q,15] and anchor [Q,3,20]')
    if not np.isfinite(anchor_logits).all():
        raise ValueError('Nonfinite anchor logits')
    records = []
    for q in range(len(probs)):
        tid = int(probs[q].argmax())
        if tid == NO_OBJECT or probs[q, tid] < threshold:
            continue
        sx, sy = FOOTPRINTS[tid]
        dims = (sx, sy, 1)
        xyz = [int(anchor_logits[q, axis, :21 - size].argmax()) for axis, size in enumerate(dims)]
        records.append(dict(id=len(records), type_id=tid, size_x=sx, size_y=sy, size_z=1,
                            anchor_x=xyz[0], anchor_y=xyz[1], anchor_z=xyz[2],
                            query_id=q, score=float(probs[q, tid])))
    return records


def set_metrics(predicted, targets):
    """Exact annotated-layout precision/recall; duplicates count as false positives."""
    truth = {tuple(map(int, b)) for b in targets}
    counts = {}
    for b in predicted:
        key = tuple(b[k] for k in ('size_x','size_y','anchor_x','anchor_y','anchor_z'))
        counts[key] = counts.get(key, 0) + 1
    tp = sum(k in truth for k in counts)
    return dict(tp=tp, predicted=len(predicted), target=len(truth),
                duplicate_bricks=sum(n - 1 for n in counts.values()))

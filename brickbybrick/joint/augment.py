"""The eight symmetries of the horizontal plane (D4) for joint85 batches.

The structural loss depends only on the decoded layout, so it has the same value
for a shape and for its rotated or mirrored copy. This module applies such a
symmetry to a batch, including the reference labels: a cell of class (type, rx, ry)
becomes the matching cell of the rotated brick. Arrays are [...,Z,Y,X]; only the
native 20x20 plane is transformed.
"""
import torch
from brickbybrick.core import FOOTPRINTS, TYPE_TO_ID
from brickbybrick.joint.encoding import START, TABLE

GRID = 20
SYMMETRIES = [(t, fx, fy) for t in (False, True) for fx in (False, True) for fy in (False, True)]


def class_permutation(transpose, flip_x, flip_y):
    """perm[k] is the class of a class-k cell after: swap x and y, then mirror x, then mirror y."""
    out = []
    for t, rx, ry in TABLE.tolist():
        sx, sy = FOOTPRINTS[t]
        if transpose:
            sx, sy, rx, ry = sy, sx, ry, rx
        if flip_x:
            rx = sx - 1 - rx
        if flip_y:
            ry = sy - 1 - ry
        out.append(int(START[TYPE_TO_ID[(sx, sy)]]) + ry * sx + rx)
    return torch.tensor(out)


PERMUTATIONS = [class_permutation(*s) for s in SYMMETRIES]
_TABLE = torch.from_numpy(TABLE.copy())


def transform_plane(array, transpose, flip_x, flip_y):
    """Apply the symmetry to the last two axes (Y, X) of the native region."""
    out = array.clone()
    region = array[..., :GRID, :GRID]
    if transpose:
        region = region.transpose(-1, -2)
    dims = [d for d, on in ((-1, flip_x), (-2, flip_y)) if on]
    if dims:
        region = region.flip(dims)
    out[..., :GRID, :GRID] = region
    return out


def augment_batch(batch, generator=None):
    """One random symmetry per sample. Returns a new batch; labels stay consistent with the input."""
    size = batch['input'].shape[0]
    choice = torch.randint(len(SYMMETRIES), (size,), generator=generator)
    out = dict(batch)
    for key in ('input', 'occupancy', 'valid_mask', 'joint_class'):
        out[key] = torch.stack([transform_plane(batch[key][i], *SYMMETRIES[int(c)]) for i, c in enumerate(choice)])
    labels = out['joint_class']
    foreground = labels >= 0
    perms = torch.stack([PERMUTATIONS[int(c)] for c in choice]).to(labels.device)        # [B,85]
    flat = torch.gather(perms, 1, labels.clamp_min(0).flatten(1)).view_as(labels)
    out['joint_class'] = torch.where(foreground, flat, labels)
    # Keep the independent-head targets consistent with the transformed joint labels.
    values = _TABLE.to(labels.device)[out['joint_class'].clamp_min(0)]                    # [B,Z,Y,X,3]
    if 'brick_type' in batch:
        out['brick_type'] = torch.where(foreground, values[..., 0], labels).to(batch['brick_type'].dtype)
    if 'anchor_offset' in batch:
        offsets = torch.stack([-values[..., 1], -values[..., 2], torch.zeros_like(values[..., 1])], 1)
        out['anchor_offset'] = (offsets * foreground[:, None]).to(batch['anchor_offset'].dtype)
    out.pop('anchor_xyz', None)   # absolute anchors are not used by the joint trainers
    return out

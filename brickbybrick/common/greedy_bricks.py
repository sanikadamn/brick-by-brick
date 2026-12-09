"""Bottom-up, largest-first packing of binary [Z,Y,X] occupancy.

Sequential geometric baseline, not a trained autoregressive model. Every
occupied voxel is covered exactly once; support and stability are not enforced.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from brickbybrick.core import FOOTPRINTS, TYPE_TO_ID


def pack_bricks(occupancy):
    free = np.asarray(occupancy)
    while free.ndim > 3 and free.shape[0] == 1:
        free = free[0]
    if free.ndim != 3 or not np.isin(free, [0, 1]).all():
        raise ValueError('Expected binary occupancy in [Z,Y,X] order')
    free = free.astype(bool, copy=True)
    nz, ny, nx = free.shape
    bricks = []
    for z in range(nz):
        # Alternate preferred orientation between layers; ties remain deterministic.
        types = sorted(FOOTPRINTS, key=lambda s: (-s[0]*s[1], -s[z % 2], s))
        for sx, sy in types:
            for y in range(ny - sy + 1):
                for x in range(nx - sx + 1):
                    if not free[z, y, x]:
                        continue
                    region = free[z, y:y+sy, x:x+sx]
                    if region.all():
                        bricks.append(dict(id=len(bricks), type_id=TYPE_TO_ID[(sx, sy)],
                                           size_x=sx, size_y=sy, size_z=1,
                                           anchor_x=x, anchor_y=y, anchor_z=z))
                        region[:] = False
    assert not free.any(), '1x1 fallback must cover all remaining occupancy'
    return bricks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input) as data:
        bricks = pack_bricks(data['input'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bricks, indent=2))
    print(f'Saved {len(bricks)} bricks to {args.out}')

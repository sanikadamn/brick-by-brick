"""Exact StableText2Brick labels. NumPy only; coordinates are ALWAYS documented.

Brick tuple: (size_x, size_y, anchor_x, anchor_y, anchor_z).
Dense array indexing: [z,y,x]; vector channel order: (x,y,z).
One grid cell = one stud footprint by one brick layer, not a physical cube.
"""
import hashlib
import re
import numpy as np

GRID = 20
IGNORE = -100
# Official BrickGPT paper, Appendix A. Orientation is part of the class.
FOOTPRINTS = ((1,1),(1,2),(2,1),(1,4),(4,1),(1,6),(6,1),
              (1,8),(8,1),(2,2),(2,4),(4,2),(2,6),(6,2))
TYPE_TO_ID = {p:i for i,p in enumerate(FOOTPRINTS)}
PATTERN = re.compile(r"(\d+)\s*[x×]\s*(\d+)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def parse_bricks(text):
    """Reject malformed/truncated strings instead of silently losing bricks."""
    if not isinstance(text, str):
        raise ValueError("bricks must be a string")
    bricks, end = [], 0
    for match in PATTERN.finditer(text):
        if text[end:match.start()].strip():
            raise ValueError(f"Unexpected text at character {end}")
        bricks.append(tuple(map(int, match.groups())))
        end = match.end()
    if text[end:].strip() or not bricks:
        raise ValueError("Empty, malformed, or truncated brick structure")
    # Canonical instance numbering only; sorting does NOT resolve layout ambiguity.
    return sorted(bricks, key=lambda b:(b[4],b[3],b[2],b[0],b[1]))


def encode(bricks, grid=GRID):
    """Make exact input/targets; fail on unknown pieces, overlaps, or bad bounds."""
    if grid < GRID:
        raise ValueError("Use grid >=20; resizing/cropping changes the brick geometry")
    if not bricks:
        raise ValueError("Empty structure")
    occ = np.zeros((grid,grid,grid), dtype=np.uint8)
    types = np.full(occ.shape, IGNORE, dtype=np.int16)
    anchors = np.full((3,*occ.shape), -1, dtype=np.int16)
    instances = np.full(occ.shape, -1, dtype=np.int16)
    for i,brick in enumerate(bricks):
        if len(brick) != 5 or any(not isinstance(v,(int,np.integer)) for v in brick):
            raise ValueError("Brick must contain five integers")
        sx,sy,x,y,z = brick
        if (sx,sy) not in TYPE_TO_ID:
            raise ValueError(f"Unsupported brick footprint {(sx,sy)}")
        if min(x,y,z)<0 or x+sx>GRID or y+sy>GRID or z>=GRID:
            raise ValueError(f"Brick outside native 20^3 domain: {brick}")
        region = (z,slice(y,y+sy),slice(x,x+sx))
        if occ[region].any():
            raise ValueError(f"Overlap at brick {brick}")
        occ[region] = 1
        types[region] = TYPE_TO_ID[(sx,sy)]
        instances[region] = i
        anchors[(slice(None),*region)] = np.array([x,y,z])[:,None,None]
    zz,yy,xx = np.indices(occ.shape, dtype=np.int16)
    offsets = anchors - np.stack([xx,yy,zz])
    offsets[:,occ==0] = 0  # background is masked out, not a valid anchor
    return dict(input=occ[None].copy(), occupancy=occ[None], brick_type=types,
                anchor_xyz=anchors, anchor_offset=offsets,
                valid_mask=occ.astype(bool), instance_id=instances,
                bricks=np.asarray(bricks,dtype=np.int16))


def geometry_hash(sample):
    """Hash native occupancy, independent of brick ordering and grid padding."""
    native = sample['occupancy'][0,:GRID,:GRID,:GRID]
    return hashlib.sha256(np.packbits(native).tobytes()).hexdigest()


def decode_targets(sample):
    """Exact ground-truth round trip. Not a repair algorithm for model predictions."""
    occ = sample['occupancy'][0].astype(bool)
    types = sample['brick_type']
    anchors = sample['anchor_xyz']
    if np.any((types[occ]<0)|(types[occ]>=len(FOOTPRINTS))):
        raise ValueError("Invalid foreground type")
    records = set()
    for z,y,x in np.argwhere(occ):
        sx,sy = FOOTPRINTS[int(types[z,y,x])]
        ax,ay,az = map(int,anchors[:,z,y,x])
        if not (az==z and ax<=x<ax+sx and ay<=y<ay+sy):
            raise ValueError("Voxel does not lie inside its predicted brick")
        records.add((sx,sy,ax,ay,az))
    return sorted(records,key=lambda b:(b[4],b[3],b[2],b[0],b[1]))


def validate(sample):
    """Check every voxel and reconstruct the original brick list exactly."""
    occ = sample['occupancy']
    if occ.ndim!=4 or occ.shape[0]!=1 or len(set(occ.shape[1:]))!=1:
        raise ValueError("Occupancy must be [1,G,G,G]")
    if not np.isin(occ,[0,1]).all():
        raise ValueError("Nonbinary occupancy")
    mask=occ[0].astype(bool)
    if not np.array_equal(sample['input'],occ):
        raise ValueError("Stored clean input differs from occupancy")
    if not np.array_equal(sample['valid_mask'],mask):
        raise ValueError("Incorrect foreground mask")
    if np.any(sample['brick_type'][~mask]!=IGNORE):
        raise ValueError("Background type is not ignored")
    if np.any(sample['anchor_xyz'][:,~mask]!=-1):
        raise ValueError("Background anchor sentinel must be -1")
    original = [tuple(map(int,b)) for b in sample['bricks']]
    recovered=decode_targets(sample)
    if sorted(original)!=sorted(recovered):
        raise ValueError("Brick-list round trip failed")
    expected=encode(original,occ.shape[-1])
    for key in expected:
        if not np.array_equal(sample[key],expected[key]):
            raise ValueError(f"Mismatch in {key}")
    if int(occ.sum())!=sum(b[0]*b[1] for b in original):
        raise ValueError("Volume mismatch")
    return True

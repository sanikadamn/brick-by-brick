"""Versioned NumPy-only joint vocabulary. Spatial axes ZYX, offsets XYZ."""
import numpy as np
from brickbybrick.core import FOOTPRINTS
VERSION='joint85_v1'
# Within a footprint: x varies fastest, then y. Physical orientation is retained.
TABLE=np.asarray([(t,rx,ry) for t,(sx,sy) in enumerate(FOOTPRINTS)
                  for ry in range(sy) for rx in range(sx)],dtype=np.int64)
START=np.cumsum([0]+[sx*sy for sx,sy in FOOTPRINTS])
assert len(TABLE)==85


def encode_joint(types,offsets,mask):
    types=np.asarray(types);offsets=np.asarray(offsets);mask=np.asarray(mask,dtype=bool)
    if types.shape!=mask.shape or offsets.shape!=(3,*mask.shape):
        raise ValueError('Expected type/mask [Z,Y,X], offset [3,Z,Y,X]')
    out=np.full(mask.shape,-100,dtype=np.int64)
    t=types[mask];d=offsets[:,mask]
    if not np.isfinite(d).all() or not np.equal(d,np.round(d)).all():
        raise ValueError('Ground-truth offsets must be finite integers')
    if not np.equal(t,np.round(t)).all() or np.any((t<0)|(t>=14)):
        raise ValueError('Invalid foreground type')
    t=t.astype(np.int64);rx,ry=-d[:2].astype(np.int64)
    sizes=np.asarray(FOOTPRINTS)[t]
    if np.any(d[2]!=0) or np.any(rx<0) or np.any(ry<0) or np.any(rx>=sizes[:,0]) or np.any(ry>=sizes[:,1]):
        raise ValueError('Anchor offset inconsistent with owning brick')
    out[mask]=START[t]+ry*sizes[:,0]+rx
    return out


def decode_joint(labels):
    labels=np.asarray(labels)
    valid=labels!=-100
    if not np.equal(labels,np.round(labels)).all() or np.any((labels[valid]<0)|(labels[valid]>=85)):
        raise ValueError('Invalid joint label')
    values=TABLE[np.where(valid,labels,0).astype(np.int64)]
    types=np.where(valid,values[...,0],-100)
    offsets=np.stack([-values[...,1],-values[...,2],np.zeros(labels.shape,dtype=np.int64)])
    offsets[:,~valid]=0
    return types,offsets

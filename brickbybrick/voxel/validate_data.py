"""Check all saved labels and verify that objects/shapes never cross splits."""
import argparse
import json
from pathlib import Path
import numpy as np
from brickbybrick.core import validate,geometry_hash


def check(root):
    root=Path(root)
    objects,geometries,structures={},{},set()
    n=0
    meta=json.loads((root/'metadata.json').read_text())
    for split in ('train','val','test'):
        rows=[json.loads(s) for s in (root/f'{split}.jsonl').read_text().splitlines() if s]
        if len(rows)!=meta['counts'][split]:
            raise ValueError('Manifest count differs from metadata')
        for row in rows:
            with np.load(root/row['file'],allow_pickle=False) as d:
                validate(d)
                if geometry_hash(d)!=row['geometry_hash']:
                    raise ValueError('Geometry hash mismatch')
            if row['structure_id'] in structures:
                raise ValueError('Duplicate selected structure')
            structures.add(row['structure_id'])
            for lookup,key in ((objects,row['object_id']),(geometries,row['geometry_hash'])):
                if key in lookup and lookup[key]!=split:
                    raise ValueError('Object or geometry split leakage')
                lookup[key]=split
            n+=1
    # Also validate memberships of discarded references (not just chosen layouts).
    for line in (root/'alternatives.jsonl').read_text().splitlines():
        group=json.loads(line)
        for row in group['alternatives']:
            key=row['object_id']
            if key in objects and objects[key]!=group['split']:
                raise ValueError('Alternative object split leakage')
            objects[key]=group['split']
            if row['source_split']=='test' and group['split']!='test':
                raise ValueError('Official test reference leaked into training')
    print(f'Validated {n} samples; exact round trips and split checks passed.')
    return n


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/prepared')
    check(p.parse_args().data)

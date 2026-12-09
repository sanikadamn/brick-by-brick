"""Validate rows, prevent split leakage, and save compressed dense targets."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from brickbybrick.core import GRID,FOOTPRINTS,encode,geometry_hash,parse_bricks,validate


def read_rows(raw):
    raw=Path(raw)
    paths=[raw] if raw.is_file() else sorted(raw.glob('*.jsonl'))
    if not paths:
        raise ValueError('No JSONL input found; run download.py first')
    for path in paths:
        with path.open(encoding='utf8') as f:
            for number,line in enumerate(f,1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as e:
                        raise ValueError(f'{path}:{number}: {e}') from e


def prepare(raw,out,grid=20,val_fraction=0.1,seed=42,layout_policy='canonical'):
    if grid<20 or not 0<=val_fraction<1 or layout_policy not in ('canonical','all'):
        raise ValueError('Invalid grid, val_fraction, or layout_policy')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('Output must be empty; choose another directory')
    rows=[]
    seen=set()
    inventory=Counter()
    for row in read_rows(raw):
        for key in ('structure_id','object_id','category_id','source_split','bricks'):
            if key not in row or not isinstance(row[key],str) or not row[key]:
                raise ValueError(f'Missing/invalid {key}')
        sid=row['structure_id']
        if sid in seen:
            raise ValueError(f'Duplicate structure_id: {sid}')
        if row['source_split'] not in ('train','test'):
            raise ValueError(f'Unsupported source_split: {row["source_split"]}')
        seen.add(sid)
        try:
            bricks=parse_bricks(row['bricks'])
            sample=encode(bricks,grid)
            validate(sample)
        except ValueError as e:
            raise ValueError(f'{sid}: {e}') from e
        inventory.update((b[0],b[1]) for b in bricks)
        item=dict(row)
        item['brick_list']=bricks
        item['geometry_hash']=geometry_hash(sample)
        rows.append(item)
        if len(rows)%2000==0:
            print(f'Validated {len(rows)} rows',flush=True)
    if not rows:
        raise ValueError('No rows')

    # Union by source object OR identical input geometry. Transitive union matters:
    # different source objects can yield the same low-resolution shape.
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:
            parent[max(a,b)]=min(a,b)
    by_object,by_geometry={},{}
    for i,r in enumerate(rows):
        for lookup,key in ((by_object,r['object_id']),(by_geometry,r['geometry_hash'])):
            if key in lookup:
                union(i,lookup[key])
            else:
                lookup[key]=i
    components=defaultdict(list)
    for i in range(len(rows)):
        components[find(i)].append(i)
    splits={}
    for members in components.values():
        # Official test rows never enter train/val. Connected training rows move
        # to test as well, so our split is intentionally not the official split.
        if any(rows[i]['source_split']=='test' for i in members):
            split='test'
        else:
            key='|'.join(sorted({rows[i]['object_id'] for i in members}))
            u=int(hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()[:16],16)/2**64
            split='val' if u<val_fraction else 'train'
        for i in members:
            splits[i]=split

    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['geometry_hash']].append(i)
    selected=[]
    alternatives=[]
    for gh,members in sorted(groups.items()):
        # Select a WHOLE observed layout, never mix voxel labels from alternatives.
        # On held-out groups prefer an actual official test reference, if present.
        candidates=[i for i in members if rows[i]['source_split']=='test'] or members
        chosen=min(candidates,key=lambda i:(rows[i]['brick_list'],rows[i]['structure_id']))
        unique_layouts={tuple(rows[i]['brick_list']) for i in members}
        alternatives.append(dict(geometry_hash=gh,split=splits[chosen],
            chosen_structure_id=rows[chosen]['structure_id'],
            unique_layout_count=len(unique_layouts),
            alternatives=[dict(structure_id=rows[i]['structure_id'],
                               object_id=rows[i]['object_id'],
                               source_split=rows[i]['source_split'],
                               bricks=rows[i]['brick_list']) for i in members]))
        selected.extend([chosen] if layout_policy=='canonical' else members)

    (out/'samples').mkdir()
    manifests={s:[] for s in ('train','val','test')}
    for n,i in enumerate(sorted(selected,key=lambda i:rows[i]['structure_id'])):
        r=rows[i]
        sample=encode(r['brick_list'],grid)
        # Numeric filenames are independent of untrusted source identifiers.
        filename=f'samples/{n:06d}.npz'
        np.savez_compressed(out/filename,**sample)
        manifests[splits[i]].append(dict(file=filename,structure_id=r['structure_id'],
            object_id=r['object_id'],category_id=r['category_id'],
            captions=r.get('captions',[]),source_split=r['source_split'],
            geometry_hash=r['geometry_hash'],brick_count=len(r['brick_list']),
            occupied_voxels=int(sample['occupancy'].sum()),
            provenance=r.get('provenance','See raw source and download metadata')))
    for split,records in manifests.items():
        with (out/f'{split}.jsonl').open('w') as f:
            for record in records:
                f.write(json.dumps(record)+'\n')
    with (out/'alternatives.jsonl').open('w') as f:
        for record in alternatives:
            f.write(json.dumps(record)+'\n')
    metadata=dict(schema_version=1,grid=grid,axis_order='ZYX',vector_order='XYZ',
        type_ignore_index=-100,anchor_background=-1,layout_policy=layout_policy,
        seed=seed,val_fraction=val_fraction,raw_rows=len(rows),
        prepared_rows=len(selected),counts={s:len(v) for s,v in manifests.items()},
        geometry_groups=len(groups),ambiguous_geometry_groups=sum(
            a['unique_layout_count']>1 for a in alternatives),
        split_components=len(components),
        official_train_rows_moved_to_test=sum(
            r['source_split']=='train' and splits[i]=='test' for i,r in enumerate(rows)),
        types=[dict(id=i,size_x=sx,size_y=sy,physical_type=f'{min(sx,sy)}x{max(sx,sy)}',
                    observed_brick_count=inventory[(sx,sy)])
               for i,(sx,sy) in enumerate(FOOTPRINTS)])
    source=Path(raw)/'download_metadata.json'
    if source.is_file():
        metadata['download']=json.loads(source.read_text())
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps({k:metadata[k] for k in ('raw_rows','prepared_rows','counts',
           'ambiguous_geometry_groups','official_train_rows_moved_to_test')},indent=2))
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,default=Path('data/prepared'))
    p.add_argument('--grid',type=int,default=20,help='20 native, or e.g. 32 for zero-padding')
    p.add_argument('--val-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--layout-policy',choices=['canonical','all'],default='canonical')
    a=p.parse_args()
    prepare(a.raw,a.out,a.grid,a.val_fraction,a.seed,a.layout_policy)

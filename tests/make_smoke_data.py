"""Make small SYNTHETIC, disjoint train/val/test splits for end-to-end checks."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brickbybrick.voxel.prepare import prepare


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    raw=a.out/'raw.jsonl'
    rows=[]
    for i in range(24):
        x=i%6;y=(i//6)*4
        rows.append(dict(structure_id=f'smoke_{i}',object_id=f'smoke_object_{i}',
            category_id='synthetic',source_split='test' if i>=20 else 'train',captions=[],
            bricks=f'2x4 ({x},{y},0)\n2x4 ({x},{y},1)'))
    raw.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    meta=prepare(raw,a.out/'prepared',val_fraction=.25)
    assert all(meta['counts'][s]>0 for s in ('train','val','test'))

"""Optional non-destructive materialization of joint labels into a NEW directory."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from brickbybrick.joint.encoding import TABLE,VERSION,encode_joint,decode_joint
from brickbybrick.core import validate

def convert(source,destination):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination or source in destination.parents:
        raise ValueError('Destination must be a separate directory, not inside source')
    if destination.exists():raise FileExistsError('Choose a new output directory')
    destination.mkdir(parents=True)
    for name in ('metadata.json','train.jsonl','val.jsonl','test.jsonl','alternatives.jsonl','download_metadata.json'):
        if (source/name).exists():shutil.copy2(source/name,destination/name)
    count=0
    for split in ('train','val','test'):
        for line in (source/f'{split}.jsonl').read_text().splitlines():
            row=json.loads(line);rel=Path(row['file'])
            if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe sample path')
            with np.load(source/rel,allow_pickle=False) as data:
                arrays={k:data[k].copy() for k in data.files}
            validate(arrays)
            joint=encode_joint(arrays['brick_type'],arrays['anchor_offset'],arrays['valid_mask'])
            typ,off=decode_joint(joint)
            if not np.array_equal(typ,arrays['brick_type']) or not np.array_equal(off,arrays['anchor_offset']):
                raise ValueError('Joint round trip failed')
            arrays['joint_class']=joint.astype(np.int16)
            target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,**arrays);count+=1
    (destination/'joint_vocabulary.json').write_text(json.dumps(dict(version=VERSION,
        fields=['oriented_type_id','relative_x','relative_y'],classes=TABLE.tolist(),background=-100),indent=2))
    print(f'Converted {count} samples. Source untouched.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();convert(a.data,a.out)

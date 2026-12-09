"""Download only required Parquet columns, with a pinned source revision."""
import argparse
import itertools
import json
import os
from pathlib import Path

REPO = 'AvaLovelace/StableText2Brick'
COLUMNS = ['structure_id','object_id','category_id','captions','bricks']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('data/raw'))
    p.add_argument('--revision',default='main')
    p.add_argument('--max-per-split',type=int,default=None,
                   help='Smoke test only: first N rows per official split (category biased)')
    args=p.parse_args()
    if args.max_per_split is not None and args.max_per_split<1:
        p.error('--max-per-split must be positive')
    from huggingface_hub import HfApi
    from datasets import load_dataset
    api=HfApi()
    revision=api.dataset_info(REPO,revision=args.revision).sha
    files=api.list_repo_files(REPO,repo_type='dataset',revision=revision)
    args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('Output must be empty; choose another directory')
    counts={}
    for split in ['train','test']:
        paths=sorted(f for f in files if f.startswith(f'data/{split}-') and f.endswith('.parquet'))
        if not paths:
            raise RuntimeError(f'No Parquet files found for {split}; check source schema')
        urls=[f'hf://datasets/{REPO}@{revision}/{f}' for f in paths]
        # Column projection avoids decoding 8,000 stability values per row.
        ds=load_dataset('parquet',data_files={split:urls},split=split,
                        streaming=True,columns=COLUMNS)
        rows=itertools.islice(ds,args.max_per_split) if args.max_per_split else ds
        target=args.out/f'{split}.jsonl'
        partial=target.with_suffix('.jsonl.partial')
        count=0
        with partial.open('w',encoding='utf8') as f:
            for row in rows:
                item={k:row[k] for k in COLUMNS}
                item['source_split']=split
                f.write(json.dumps(item)+'\n')
                count+=1
                if count%2000==0:
                    print(f'{split}: {count}',flush=True)
        if count==0:
            raise RuntimeError(f'Empty source split: {split}')
        os.replace(partial,target)
        counts[split]=count
        print(f'{split}: wrote {count} rows',flush=True)
    (args.out/'download_metadata.json').write_text(json.dumps(dict(
        repo=REPO,revision=revision,counts=counts,columns=COLUMNS,
        max_per_split=args.max_per_split),indent=2))


if __name__=='__main__':
    main()

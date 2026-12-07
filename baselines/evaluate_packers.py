"""Dataset-wide comparison of voxel-to-brick packers on one prepared split.

Every method receives the same clean occupancy grid (the union of the reference
bricks) and is audited with brick_audit.audit_bricks. Methods:

  reference              The StableText2Brick layout itself (physics-filtered by its authors).
  greedy                 greedy_bricks.pack_bricks: largest-first, per layer.
  brickgpt_greedy        Official BrickGPT packer, greedy initialisation only.
  brickgpt_connectivity  Official BrickGPT packer with connectivity delete-and-rebuild.
  joint85_raw            Learned Joint85 votes, no repair (may overlap).
  joint85_repaired       Joint85 followed by shrink_bricks overlap repair.

Timings are per structure inside one worker process and exclude loading and auditing.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from baselines.brickgpt import pack_brickgpt  # noqa: E402
from brick_audit import audit_bricks, decode_votes  # noqa: E402
from core import TYPE_TO_ID  # noqa: E402
from greedy_bricks import pack_bricks  # noqa: E402

METHODS = ('reference', 'greedy', 'brickgpt_greedy', 'brickgpt_connectivity',
           'joint85_raw', 'joint85_repaired')
STATE = {}


def init_worker(data, methods, checkpoint, seed):
    STATE.update(data=Path(data), methods=methods, seed=seed, model=None)
    if any(m.startswith('joint85') for m in methods):
        import torch
        from joint_model import JointBrickUNet
        torch.set_num_threads(1)
        cp = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = JointBrickUNet(**cp['model_config']).eval()
        model.load_state_dict(cp['model'])
        STATE['model'] = model


def reference_bricks(array):
    return [dict(id=i, type_id=TYPE_TO_ID[(int(sx), int(sy))], size_x=int(sx), size_y=int(sy), size_z=1,
                 anchor_x=int(x), anchor_y=int(y), anchor_z=int(z))
            for i, (sx, sy, x, y, z) in enumerate(array)]


def joint85_raw(occ):
    import torch
    with torch.inference_mode():
        pred = STATE['model'](torch.from_numpy(occ[None, None].astype(np.float32)))
        p = pred['occupancy'][0, 0].sigmoid().numpy()
        t = pred['brick_type'][0].argmax(0).numpy()
        o = pred['anchor_offset'][0].numpy()
    return decode_votes(p, t, o)[0]


def evaluate_one(record):
    from shrink_bricks import shrink_bricks
    with np.load(STATE['data'] / record['file']) as sample:
        occ = sample['occupancy'][0, :20, :20, :20].astype(np.uint8)
        target = sample['bricks']
    rows = []
    raw = None
    raw_seconds = 0.0
    for method in STATE['methods']:
        start = time.perf_counter()
        if method == 'reference':
            bricks = reference_bricks(target)
        elif method == 'greedy':
            bricks = pack_bricks(occ)
        elif method == 'brickgpt_greedy':
            bricks = pack_brickgpt(occ, stage='greedy', seed=STATE['seed'])[0]
        elif method == 'brickgpt_connectivity':
            bricks = pack_brickgpt(occ, stage='connectivity', seed=STATE['seed'])[0]
        elif method == 'joint85_raw':
            raw = joint85_raw(occ)
            bricks = raw
        elif method == 'joint85_repaired':
            reused = raw is not None
            bricks = shrink_bricks(raw if reused else joint85_raw(occ))[0]
        else:
            raise ValueError(method)
        seconds = time.perf_counter() - start
        if method == 'joint85_raw':
            raw_seconds = seconds
        elif method == 'joint85_repaired' and reused:
            seconds += raw_seconds  # report forward + decode + repair, as the repaired model costs
        stats = audit_bricks(bricks, occ)[0]
        rows.append(dict(
            structure_id=record['structure_id'], category_id=record['category_id'], method=method,
            occupied_voxels=stats['reference_voxel_count'], bricks=stats['brick_count'],
            missing_voxels=stats['missing_required_voxels'],
            extra_voxels=stats['extra_voxels_outside_reference'],
            overlap_voxels=stats['overlap_voxel_count'],
            overlapping_bricks=stats['overlapping_brick_count'],
            stud_components=stats['stud_connected_components'],
            single_component=int(stats['all_bricks_stud_connected']),
            ungrounded_bricks=stats['bricks_without_path_to_baseplate'],
            seconds=seconds))
    return rows


def summarise(rows):
    by_method = defaultdict(list)
    for row in rows:
        by_method[row['method']].append(row)
    summary = {}
    for method, items in by_method.items():
        col = lambda key: np.array([r[key] for r in items], dtype=np.float64)
        occupied = col('occupied_voxels').sum()
        summary[method] = dict(
            structures=len(items),
            bricks_total=int(col('bricks').sum()), bricks_mean=float(col('bricks').mean()),
            missing_voxels_total=int(col('missing_voxels').sum()),
            coverage_pct=float(100 * (1 - col('missing_voxels').sum() / occupied)),
            extra_voxels_total=int(col('extra_voxels').sum()),
            overlap_voxels_total=int(col('overlap_voxels').sum()),
            overlapping_bricks_total=int(col('overlapping_bricks').sum()),
            exact_cover_pct=float(100 * np.mean((col('missing_voxels') == 0) & (col('extra_voxels') == 0)
                                                & (col('overlap_voxels') == 0))),
            stud_components_mean=float(col('stud_components').mean()),
            stud_components_median=float(np.median(col('stud_components'))),
            single_component_pct=float(100 * col('single_component').mean()),
            fully_grounded_pct=float(100 * np.mean(col('ungrounded_bricks') == 0)),
            ungrounded_bricks_total=int(col('ungrounded_bricks').sum()),
            median_ms=float(1000 * np.median(col('seconds'))),
            mean_ms=float(1000 * col('seconds').mean()))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/prepared'))
    p.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--checkpoint', type=Path,
                   default=Path('artifacts/bunny/joint_checkpoints/joint85_c32_wd1e2/best.pt'))
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='Smoke test only: first N structures')
    args = p.parse_args()
    records = [json.loads(line) for line in (args.data / f'{args.split}.jsonl').read_text().splitlines()]
    if args.limit:
        records = records[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    with Pool(args.workers, init_worker, (args.data, args.methods, args.checkpoint, args.seed)) as pool:
        for n, result in enumerate(pool.imap(evaluate_one, records, chunksize=8), 1):
            rows.extend(result)
            if n % 250 == 0:
                print(f'{n}/{len(records)} structures', flush=True)
    summary = summarise(rows)
    with (args.out / 'per_structure.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'summary.json').write_text(json.dumps(dict(
        split=args.split, structures=len(records), limit=args.limit, seed=args.seed,
        workers=args.workers, checkpoint=str(args.checkpoint), wall_seconds=time.perf_counter() - start,
        methods=summary), indent=2))
    for method in args.methods:
        s = summary[method]
        print(f"{method:22s} bricks/obj {s['bricks_mean']:7.1f} | missing {s['missing_voxels_total']:7d} | "
              f"overlap bricks {s['overlapping_bricks_total']:7d} | components {s['stud_components_mean']:5.2f} | "
              f"single {s['single_component_pct']:5.1f}% | {s['median_ms']:7.1f} ms")


if __name__ == '__main__':
    main()

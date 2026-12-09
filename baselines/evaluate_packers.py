"""Dataset-wide comparison of voxel-to-brick packers on one prepared split.

Every method receives the same clean occupancy grid (the union of the reference
bricks) and is audited with brick_audit.audit_bricks. Methods:

  reference              The StableText2Brick layout itself (physics-filtered by its authors).
  greedy                 greedy_bricks.pack_bricks: largest-first, per layer.
  brickgpt_greedy        Official BrickGPT packer, greedy initialisation only.
  brickgpt_connectivity  Official BrickGPT packer with connectivity delete-and-rebuild.
  brickgpt_budget / _restarts / _repair / _restarts_repair
                         Enhancements in baselines/enhanced.py on top of the official packer.
  joint85_raw            Learned Joint85 votes, no repair (may overlap).
  joint85_repaired       Joint85 followed by shrink_bricks overlap repair.
  joint85_refined        Joint85 votes after label-free test-time refinement on the input shape
                         (structural_losses.refine_votes, --refine-steps gradient steps), no repair.
  joint85_refined_repaired  The refined votes followed by shrink_bricks.
                         The two refined methods run only when named in --methods.

Two options change every joint85 method, and both are off by default so earlier numbers reproduce:
  --mask-votes  Each voxel of the input shape votes for its best class among bricks that lie inside
                the shape (structural_losses.masked_votes). No brick leaves the shape and the raw
                bricks cover it exactly; the occupancy head is not used.
  --fill-gaps   shrink_bricks(fill=True): the cells a shrunk brick still owns are tiled by further
                pieces of it, so the repair opens no gap. With both options a repaired layout is
                always an exact, overlap-free cover of the shape.

Timings are per structure inside one worker process and exclude loading and auditing.

--stability adds a physical stability verdict per layout from baselines/stability_highs.analyze_bricks
(HiGHS port of BrickGPT's analysis, default solver and RESIDUAL_TOL): stable, stable_zero_tol, the reason
(STABILITY_REASONS), max_force_ratio, max_residual, the solve that produced it and stability_seconds, which
is kept out of `seconds`. joint85_raw is not analysed (its bricks intersect) and an empty layout is unstable.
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
from baselines.enhanced import pack_enhanced  # noqa: E402
from brickbybrick.common.brick_audit import audit_bricks, decode_votes  # noqa: E402
from brickbybrick.core import TYPE_TO_ID  # noqa: E402
from brickbybrick.common.greedy_bricks import pack_bricks  # noqa: E402

METHODS = ('reference', 'greedy', 'brickgpt_greedy', 'brickgpt_connectivity',
           'brickgpt_budget', 'brickgpt_restarts', 'brickgpt_repair', 'brickgpt_restarts_repair',
           'joint85_raw', 'joint85_repaired', 'joint85_refined', 'joint85_refined_repaired')
STABILITY_REASONS = ('stable', 'floating', 'collision', 'out_of_bounds', 'residual', 'capacity', 'solver', 'empty')
STABILITY_COLUMNS = ('stable', 'stable_zero_tol', 'stability_reason', 'max_force_ratio', 'max_residual',
                     'stability_solver', 'stability_attempts', 'stability_seconds')
STATE = {}


def init_worker(data, methods, checkpoint, seed, stability=False, refine_steps=200, mask_votes=False,
                fill_gaps=False):
    STATE.update(data=Path(data), methods=methods, seed=seed, model=None, stability=stability,
                 refine_steps=refine_steps, mask_votes=mask_votes, fill_gaps=fill_gaps)
    if any(m.startswith('joint85') for m in methods):
        import torch
        from brickbybrick.joint.model import JointBrickUNet
        torch.set_num_threads(1)
        cp = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = JointBrickUNet(**cp['model_config']).eval()
        model.load_state_dict(cp['model'])
        STATE['model'] = model
        if mask_votes or any('refined' in m for m in methods):
            from brickbybrick.structural.losses import VoteGeometry
            STATE['geometry'] = VoteGeometry()


def reference_bricks(array):
    return [dict(id=i, type_id=TYPE_TO_ID[(int(sx), int(sy))], size_x=int(sx), size_y=int(sy), size_z=1,
                 anchor_x=int(x), anchor_y=int(y), anchor_z=int(z))
            for i, (sx, sy, x, y, z) in enumerate(array)]


def joint85_raw(occ, refine_steps=0):
    import torch
    with torch.inference_mode():
        pred = STATE['model'](torch.from_numpy(occ[None, None].astype(np.float32)))
        p = pred['occupancy'][0, 0].sigmoid().numpy()
        t = pred['brick_type'][0].argmax(0).numpy()
        o = pred['anchor_offset'][0].numpy()
    if refine_steps or STATE['mask_votes']:
        from brickbybrick.joint.encoding import decode_joint
        from brickbybrick.structural.losses import masked_votes, refine_votes
        shape = torch.from_numpy(occ[None] > 0)
        votes = pred['joint_logits'].clone()[:, :, :20, :20, :20]
        if refine_steps:
            # Lower the structural terms of this one prediction by gradient steps on its vote logits.
            votes = refine_votes(votes, shape, STATE['geometry'], steps=refine_steps)
        if STATE['mask_votes']:
            # The shape is the input: it says who votes and which bricks stay inside it.
            labels, p = masked_votes(votes, shape, STATE['geometry'])[0], occ.astype(np.float32)
        else:
            labels = votes[0].argmax(0)
        t, o = decode_joint(labels.numpy())
    return decode_votes(p, t, o)[0]


def stability_columns(method, bricks):
    """The --stability columns of one layout. Pre-check failures (floating, collision, out_of_bounds) are not
    solved; residual = a residual above RESIDUAL_TOL; capacity = residuals within it, a friction force at or
    above capacity; solver = no optimal solve after the built-in retries."""
    from baselines.stability_highs import RESIDUAL_TOL, analyze_bricks
    out = dict.fromkeys(STABILITY_COLUMNS, '')
    if method == 'joint85_raw':  # intersecting bricks: not analysed
        return out
    if not bricks:  # analyze_bricks would call an empty structure stable
        return dict(out, stable=0, stable_zero_tol=0, stability_reason='empty', stability_seconds=0.0)
    start = time.perf_counter()
    r = analyze_bricks(bricks)
    seconds = time.perf_counter() - start
    if r['stable']:
        reason = 'stable'
    elif r['has_floating_bricks']:
        reason = 'floating'
    elif r['has_collisions']:
        reason = 'collision'
    elif r['has_out_of_bounds']:
        reason = 'out_of_bounds'
    elif not r['optimal']:
        reason = 'solver'
    else:
        reason = 'residual' if r['max_residual'] > RESIDUAL_TOL else 'capacity'
    blank = lambda value: '' if value is None else value
    return dict(stable=int(r['stable']), stable_zero_tol=int(r['stable_zero_tol']), stability_reason=reason,
                max_force_ratio=blank(r.get('max_force_ratio')), max_residual=blank(r.get('max_residual')),
                stability_solver=r.get('solver', ''), stability_attempts=r.get('solver_attempts', ''),
                stability_seconds=seconds)


def summarise_stability(items):
    """Summary of the --stability columns of one method; all null when it was not analysed (joint85_raw)."""
    done = [r for r in items if r['stable'] != '']
    if not done:
        return dict(stable_pct=None, stable_count=None, stable_zero_tol_pct=None, stability_reasons=None,
                    stability_median_ms=None, stability_mean_ms=None, stability_fallback_solves=None)
    seconds = np.array([r['stability_seconds'] for r in done], dtype=np.float64)
    return dict(
        stable_pct=100 * sum(r['stable'] for r in done) / len(items),
        stable_count=sum(r['stable'] for r in done),
        stable_zero_tol_pct=100 * sum(r['stable_zero_tol'] for r in done) / len(items),
        stability_reasons={reason: sum(r['stability_reason'] == reason for r in done) for reason in STABILITY_REASONS},
        stability_median_ms=float(1000 * np.median(seconds)), stability_mean_ms=float(1000 * seconds.mean()),
        # optimal solves that needed a retry (stability_highs.SOLVER_FALLBACKS)
        stability_fallback_solves=sum(r['stability_attempts'] not in ('', 1) and r['stability_reason'] != 'solver'
                                      for r in done))


def evaluate_one(record):
    from brickbybrick.common.shrink_bricks import shrink_bricks
    with np.load(STATE['data'] / record['file']) as sample:
        occ = sample['occupancy'][0, :20, :20, :20].astype(np.uint8)
        target = sample['bricks']
    rows = []
    raw = refined = None
    raw_seconds = refined_seconds = 0.0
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
        elif method in ('brickgpt_budget', 'brickgpt_restarts', 'brickgpt_repair', 'brickgpt_restarts_repair'):
            bricks = pack_enhanced(occ, method=method[len('brickgpt_'):], seed=STATE['seed'])[0]
        elif method == 'joint85_raw':
            raw = joint85_raw(occ)
            bricks = raw
        elif method == 'joint85_repaired':
            reused = raw is not None
            bricks = shrink_bricks(raw if reused else joint85_raw(occ), fill=STATE['fill_gaps'])[0]
        elif method == 'joint85_refined':
            refined = joint85_raw(occ, STATE['refine_steps'])
            bricks = refined
        elif method == 'joint85_refined_repaired':
            reused = refined is not None
            bricks = shrink_bricks(refined if reused else joint85_raw(occ, STATE['refine_steps']),
                                   fill=STATE['fill_gaps'])[0]
        else:
            raise ValueError(method)
        seconds = time.perf_counter() - start
        if method == 'joint85_raw':
            raw_seconds = seconds
        elif method == 'joint85_repaired' and reused:
            seconds += raw_seconds  # report forward + decode + repair, as the repaired model costs
        elif method == 'joint85_refined':
            refined_seconds = seconds
        elif method == 'joint85_refined_repaired' and reused:
            seconds += refined_seconds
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
        if STATE['stability']:
            rows[-1].update(stability_columns(method, bricks))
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
            # an exact, overlap-free cover of the shape whose every brick reaches the baseplate
            valid_pct=float(100 * np.mean((col('missing_voxels') == 0) & (col('extra_voxels') == 0)
                                          & (col('overlap_voxels') == 0) & (col('ungrounded_bricks') == 0))),
            ungrounded_bricks_total=int(col('ungrounded_bricks').sum()),
            median_ms=float(1000 * np.median(col('seconds'))),
            mean_ms=float(1000 * col('seconds').mean()))
        if 'stable' in items[0]:
            summary[method].update(summarise_stability(items))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/prepared'))
    p.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=[m for m in METHODS if 'refined' not in m])
    p.add_argument('--checkpoint', type=Path,
                   default=Path('artifacts/bunny/joint_checkpoints/joint85_c32_wd1e2/best.pt'))
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='Smoke test only: first N structures')
    p.add_argument('--stability', action='store_true', help='Add the physical stability columns (LP per layout)')
    p.add_argument('--refine-steps', type=int, default=200, help='Gradient steps of the joint85_refined methods')
    p.add_argument('--mask-votes', action='store_true', help='joint85: vote only for bricks inside the input shape')
    p.add_argument('--fill-gaps', action='store_true', help='joint85: the repair tiles the cells a shrunk brick keeps')
    args = p.parse_args()
    records = [json.loads(line) for line in (args.data / f'{args.split}.jsonl').read_text().splitlines()]
    if args.limit:
        records = records[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    with Pool(args.workers, init_worker,
              (args.data, args.methods, args.checkpoint, args.seed, args.stability, args.refine_steps,
               args.mask_votes, args.fill_gaps)) as pool:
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
        **(dict(refine_steps=args.refine_steps) if any('refined' in m for m in args.methods) else {}),
        mask_votes=args.mask_votes, fill_gaps=args.fill_gaps,
        **(dict(stability=True) if args.stability else {}), methods=summary), indent=2))
    for method in args.methods:
        s = summary[method]
        stable = ''
        if args.stability:
            stable = ' | stable ' + ('     -' if s['stable_pct'] is None else f"{s['stable_pct']:5.1f}%")
        print(f"{method:22s} bricks/obj {s['bricks_mean']:7.1f} | missing {s['missing_voxels_total']:7d} | "
              f"overlap bricks {s['overlapping_bricks_total']:7d} | components {s['stud_components_mean']:5.2f} | "
              f"single {s['single_component_pct']:5.1f}% | grounded {s['fully_grounded_pct']:5.1f}% | "
              f"valid {s['valid_pct']:5.1f}% | {s['median_ms']:7.1f} ms{stable}")


if __name__ == '__main__':
    main()

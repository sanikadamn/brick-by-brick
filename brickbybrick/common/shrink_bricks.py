"""Greedy discrete shrinking of audit bricks. NumPy only; no mesh scaling."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from brickbybrick.core import FOOTPRINTS, TYPE_TO_ID
from brickbybrick.common.brick_audit import audit_bricks, voxel_grid

GEOMETRY = ('size_x', 'size_y', 'size_z', 'anchor_x', 'anchor_y', 'anchor_z')


def validate_bricks(bricks):
    """Copy and validate audit-format records; preserve unique source IDs."""
    if not isinstance(bricks, list):
        raise ValueError('bricks.json must contain a list of brick records')
    result = []
    ids = set()
    for i, source in enumerate(bricks):
        if not isinstance(source, dict):
            raise ValueError(f'Brick {i}: expected a dictionary')
        b = dict(source)
        b.setdefault('id', i)
        b.setdefault('size_z', 1)
        for key in ('id', *GEOMETRY):
            v = b.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise ValueError(f'Brick {i}: {key} must be an integer')
            b[key] = int(v)
        if b['id'] in ids:
            raise ValueError('Duplicate source brick ID')
        ids.add(b['id'])
        sx, sy, sz, x, y, z = (b[k] for k in GEOMETRY)
        if (sx, sy) not in TYPE_TO_ID or sz != 1:
            raise ValueError(f'Brick {i}: unsupported brick dimensions')
        if min(x, y, z) < 0 or x + sx > 20 or y + sy > 20 or z >= 20:
            raise ValueError(f'Brick {i}: outside native 20-cube domain')
        tid = TYPE_TO_ID[(sx, sy)]
        if 'type_id' in b and b['type_id'] != tid:
            raise ValueError(f'Brick {i}: type_id disagrees with dimensions')
        b['type_id'] = tid
        for key in ('votes', 'vote_fraction', 'mean_occupancy_probability'):
            v = b.get(key, 0)
            if isinstance(v, bool) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v) or v < 0:
                raise ValueError(f'Brick {i}: invalid {key}')
        result.append(b)
    return result


def region(b):
    return (b['anchor_z'], slice(b['anchor_y'], b['anchor_y'] + b['size_y']),
            slice(b['anchor_x'], b['anchor_x'] + b['size_x']))


def geometry(b):
    return {k: b[k] for k in ('type_id', *GEOMETRY)}


def sequential(bricks):
    return [dict(b, id=i) for i, b in enumerate(bricks)]


def shrink_bricks(bricks, priority='votes', anchor_mode='contained', on_unfit='drop', fill=False):
    """One contained supported replacement per input brick, or an explicit drop.

    Earlier accepted bricks are fixed. Maximize retained area for the current
    brick, then minimize anchor displacement. This is greedy, not a global
    packing optimizer. No reference labels are used to choose replacements.

    fill=True keeps placing contained pieces of the same source brick, largest
    first, until none of its cells is free. The union of the bricks is then
    preserved exactly: the repair removes overlaps without opening gaps.
    """
    if priority not in ('votes', 'largest', 'input') or anchor_mode not in ('contained', 'fixed') or on_unfit not in ('drop', 'error'):
        raise ValueError('Invalid priority, anchor_mode or on_unfit')
    source = validate_bricks(bricks)
    if priority == 'votes':
        order = sorted(range(len(source)), key=lambda i: (
            -source[i].get('votes', 0), -source[i].get('vote_fraction', 0),
            -(source[i]['size_x'] * source[i]['size_y']), i))
    elif priority == 'largest':
        order = sorted(range(len(source)), key=lambda i: (
            -(source[i]['size_x'] * source[i]['size_y']), -source[i].get('votes', 0), i))
    else:
        order = list(range(len(source)))
    occupied = np.zeros((20, 20, 20), dtype=bool)
    output, changes = [], []
    for rank, index in enumerate(order):
        old = source[index]
        ox, oy, z = (old[k] for k in ('anchor_x', 'anchor_y', 'anchor_z'))
        sx, sy = old['size_x'], old['size_y']
        candidates = []
        for tid, (nx, ny) in enumerate(FOOTPRINTS):
            if nx > sx or ny > sy:
                continue
            xs = (ox,) if anchor_mode == 'fixed' else range(ox, ox + sx - nx + 1)
            ys = (oy,) if anchor_mode == 'fixed' else range(oy, oy + sy - ny + 1)
            for y in ys:
                for x in xs:
                    # Prefer largest area, least displacement, then deterministic type/Y/X.
                    candidates.append((-(nx * ny), (x - ox) + (y - oy), tid, y, x))
        candidates.sort()

        def first_free():
            for _, _, tid, y, x in candidates:
                nx, ny = FOOTPRINTS[tid]
                b = dict(type_id=tid, size_x=nx, size_y=ny, size_z=1,
                         anchor_x=x, anchor_y=y, anchor_z=z)
                if not occupied[region(b)].any():
                    return b

        chosen = first_free()
        change = dict(source_index=index, source_id=old['id'], processing_rank=rank,
                      before=geometry(old))
        if chosen is None:
            reason = 'no_supported_nonoverlapping_contained_replacement'
            if on_unfit == 'error':
                raise ValueError(f"Source brick {old['id']}: {reason}; no output written. "
                                 'This is a greedy failure, not a proof of global infeasibility.')
            change.update(action='dropped', reason=reason, output_id=None, after=None,
                          removed_brick_voxels=sx * sy)
        else:
            chosen['id'] = len(output)
            chosen['source_id'] = old['id']
            # These are provenance, NOT confidence/votes for the repaired brick.
            for key in ('votes', 'vote_fraction', 'mean_occupancy_probability'):
                if key in old:
                    chosen['source_' + key] = old[key]
            unchanged = geometry(old) == geometry(chosen)
            chosen['repair_action'] = 'unchanged' if unchanged else 'shrunk'
            occupied[region(chosen)] = True
            output.append(chosen)
            change.update(action=chosen['repair_action'], output_id=chosen['id'],
                          after=geometry(chosen),
                          removed_brick_voxels=sx * sy - chosen['size_x'] * chosen['size_y'])
            if fill:
                # The cells this brick still owns are tiled by further pieces of it.
                change['filled_output_ids'] = []
                while (piece := first_free()) is not None:
                    piece.update(id=len(output), source_id=old['id'], repair_action='filled')
                    occupied[region(piece)] = True
                    output.append(piece)
                    change['filled_output_ids'].append(piece['id'])
                    change['removed_brick_voxels'] -= piece['size_x'] * piece['size_y']
        changes.append(change)
    return output, sorted(changes, key=lambda c: c['source_index'])


def read_reference(path, key):
    if path.suffix == '.npy':
        value = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as data:
            if key not in data:
                raise ValueError(f'Reference has keys {data.files}; choose --reference-key')
            value = data[key].copy()
    return voxel_grid(value)[:20, :20, :20]


def plot_comparison(out, before, after):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    score = ((before['coverage_count'] > 1) | (before['assembled_occupancy'] & ~after['assembled_occupancy'])).sum(axis=(1, 2))
    z = int(score.argmax()) if score.any() else int(before['reference'].sum(axis=(1, 2)).argmax())
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout='constrained')
    vmax = max(1, int(before['coverage_count'].max()))
    for row, (name, arrays) in enumerate((('Before', before), ('After', after))):
        for col, (key, label) in enumerate((('coverage_count', 'Coverage multiplicity'), ('overlap_mask', 'Overlaps'), ('missing_mask', 'Missing required voxels'))):
            ax = axes[row, col]
            im = ax.imshow(arrays[key][z], origin='lower', vmin=0,
                           vmax=vmax if col == 0 else 1, cmap='viridis')
            fig.colorbar(im, ax=ax)
            ax.set(title=f'{name}: {label}', xlabel='x', ylabel='y')
    fig.suptitle(f'Discrete brick shrinking: layer z={z}')
    fig.savefig(out / 'repair_slice.png', dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--audit-dir', type=Path, help='Previous audit_checkpoint.py output')
    src.add_argument('--bricks', type=Path, help='Audit-format bricks.json')
    p.add_argument('--reference', type=Path, help='Optional required occupancy .npy/.npz')
    p.add_argument('--reference-key', default='input')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--priority', choices=['votes', 'largest', 'input'], default='votes')
    p.add_argument('--anchor-mode', choices=['contained', 'fixed'], default='contained')
    p.add_argument('--on-unfit', choices=['drop', 'error'], default='drop')
    p.add_argument('--fill', action='store_true', help='Tile the cells a shrunk brick still owns, so no gap opens')
    p.add_argument('--no-plot', action='store_true')
    a = p.parse_args()
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error('--out must be a new or empty directory')
    source_path = a.audit_dir / 'bricks.json' if a.audit_dir else a.bricks
    original = validate_bricks(json.loads(source_path.read_text()))
    before, before_details, before_arrays = audit_bricks(sequential(original), np.zeros((20, 20, 20), dtype=bool))
    if a.reference:
        reference = read_reference(a.reference, a.reference_key)
        reference_source = f'{a.reference.resolve()}:{a.reference_key}'
    elif a.audit_dir:
        reference_path = a.audit_dir / 'audit_arrays.npz'
        reference = read_reference(reference_path, 'reference')
        reference_source = f'{reference_path.resolve()}:reference'
    else:
        reference = before_arrays['assembled_occupancy'].copy()
        reference_source = 'original brick union (no external target supplied)'
    before, before_details, before_arrays = audit_bricks(sequential(original), reference)
    repaired, changes = shrink_bricks(original, a.priority, a.anchor_mode, a.on_unfit, a.fill)
    after, after_details, after_arrays = audit_bricks(repaired, reference)
    lost = before_arrays['assembled_occupancy'] & ~after_arrays['assembled_occupancy']
    gained = after_arrays['assembled_occupancy'] & ~before_arrays['assembled_occupancy']
    if after['overlap_voxel_count'] or gained.any():
        raise RuntimeError('Internal error: repair violated nonoverlap/containment invariant')
    counts = Counter(c['action'] for c in changes)
    repair = dict(priority=a.priority, anchor_mode=a.anchor_mode, on_unfit=a.on_unfit, fill=a.fill,
                  filled_pieces=sum(len(c.get('filled_output_ids', ())) for c in changes),
                  unchanged_bricks=counts['unchanged'], shrunk_bricks=counts['shrunk'],
                  dropped_bricks=counts['dropped'], lost_union_voxels=int(lost.sum()),
                  newly_missing_required_voxels=int((lost & reference).sum()),
                  algorithm='greedy one supported contained replacement per source brick',
                  caveat='No global optimality, coverage preservation or structural stability guarantee')
    report = dict(before=before, after=after, repair=repair,
                  provenance=dict(bricks=str(source_path.resolve()), reference=reference_source,
                                  before_audit_id_to_source_id=[b['id'] for b in original]),
                  geometry_before=before_details, geometry_after=after_details)
    # All geometry and feasibility checks complete before writing a result.
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'repair_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (a.out / 'changes.json').write_text(json.dumps(changes, indent=2, allow_nan=False))
    (a.out / 'bricks.json').write_text(json.dumps(repaired, indent=2, allow_nan=False))
    fields = ['id', 'source_id', 'type_id', *GEOMETRY, 'repair_action',
              'source_votes', 'source_vote_fraction', 'source_mean_occupancy_probability']
    with (a.out / 'bricks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(repaired)
    (a.out / 'bricks.txt').write_text(''.join(
        f"{b['size_x']}x{b['size_y']} ({b['anchor_x']},{b['anchor_y']},{b['anchor_z']})\n" for b in repaired))
    inventory = Counter(f"{min(b['size_x'], b['size_y'])}x{max(b['size_x'], b['size_y'])}" for b in repaired)
    (a.out / 'parts_inventory.json').write_text(json.dumps(dict(inventory), indent=2))
    np.savez_compressed(a.out / 'audit_arrays.npz', **after_arrays)
    np.savez_compressed(a.out / 'comparison_arrays.npz', before_coverage=before_arrays['coverage_count'],
                        after_coverage=after_arrays['coverage_count'], reference=reference,
                        lost_union_mask=lost, newly_missing_mask=lost & reference)
    for name, mask in [('lost_union', lost), ('newly_missing', lost & reference)] + [
            (n, after_arrays[n + '_mask']) for n in ('missing', 'extra', 'overlap', 'cavity', 'bbox_empty')]:
        with (a.out / f'{name}_voxels.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'z'])
            writer.writerows(np.argwhere(mask)[:, ::-1].tolist())
    if not a.no_plot:
        plot_comparison(a.out, before_arrays, after_arrays)
    print(json.dumps(dict(before=before, after=after, repair=repair), indent=2))
    print(f'Repaired bricks and report: {a.out.resolve()}')


if __name__ == '__main__':
    main()

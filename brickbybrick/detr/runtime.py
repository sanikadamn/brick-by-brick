"""Checkpoint loading, direct query decoding and raw assembly evaluation."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from brickbybrick.core import FOOTPRINTS
from brickbybrick.detr.geometry import VERSION, decode_queries, set_metrics
from brickbybrick.common.brick_audit import audit_bricks
from brickbybrick.common.training_utils import (ExperimentLogger, append_json, autocast, resolve_device,
                            save_checkpoint, seed_all, data_fingerprint as base_fingerprint)


def data_fingerprint(root):
    digest, metadata = base_fingerprint(root)
    return hashlib.sha256((digest + VERSION + str(FOOTPRINTS)).encode()).hexdigest(), metadata


def move_batch(batch, device):
    return {**batch, 'input': batch['input'].to(device, non_blocking=True),
            'occupancy': batch['occupancy'].to(device, non_blocking=True),
            'targets': [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in batch['targets']]}


def load_checkpoint(path, device):
    from brickbybrick.detr.model import BrickDETR
    with Path(path).open('rb') as f:
        if f.read(80).startswith(b'version https://git-lfs.github.com'):
            raise ValueError('Supply the real weights, not a Git LFS pointer')
    cp = torch.load(path, map_location='cpu', weights_only=False)
    if cp.get('representation') != VERSION:
        raise ValueError('This entry point requires a brick_detr_v1 checkpoint')
    if cp.get('footprints') != [list(t) for t in FOOTPRINTS]:
        raise ValueError('Checkpoint brick vocabulary differs')
    model = BrickDETR(**cp['model_config']).to(device)
    model.load_state_dict(cp['model'])
    model.eval()
    return cp, model


def export_sample(out, bricks, reference, raw, provenance, threshold, plot=True):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new sample output directory')
    out.mkdir(parents=True, exist_ok=True)
    summary, detail, arrays = audit_bricks(bricks, reference)
    decoding = dict(queries=int(raw['type_logits'].shape[0]), accepted_bricks=len(bricks),
                    threshold=threshold, selection='best type must beat no-object and exceed threshold',
                    anchor_decoding='type-conditioned categorical argmax',
                    deduplication=False, overlap_suppression=False)
    (out / 'report.json').write_text(json.dumps(dict(summary=summary, decoding=decoding,
        provenance=provenance, geometry=detail), indent=2, allow_nan=False))
    (out / 'bricks.json').write_text(json.dumps(bricks, indent=2, allow_nan=False))
    fields = ['id','type_id','size_x','size_y','size_z','anchor_x','anchor_y','anchor_z','query_id','score']
    with (out / 'bricks.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(bricks)
    (out / 'bricks.txt').write_text(''.join(f"{b['size_x']}x{b['size_y']} ({b['anchor_x']},{b['anchor_y']},{b['anchor_z']})\n" for b in bricks))
    inventory = {}
    for b in bricks:
        key = f"{min(b['size_x'],b['size_y'])}x{max(b['size_x'],b['size_y'])}"
        inventory[key] = inventory.get(key, 0) + 1
    (out / 'parts_inventory.json').write_text(json.dumps(inventory, indent=2))
    np.savez_compressed(out / 'audit_arrays.npz', **arrays)
    np.savez_compressed(out / 'raw_query_prediction.npz', **raw)
    for name in ('missing','overlap','extra','bbox_empty','cavity'):
        with (out / f'{name}_voxels.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['x','y','z'])
            writer.writerows(np.argwhere(arrays[name + '_mask'])[:, ::-1].tolist())
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        score = (arrays['missing_mask'] | arrays['overlap_mask'] | arrays['extra_mask']).sum((1,2))
        z = int(score.argmax()) if score.any() else int(arrays['reference'].sum((1,2)).argmax())
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout='constrained')
        for ax, key in zip(axes.flat, ('reference','assembled_occupancy','coverage_count','missing_mask','overlap_mask','cavity_mask')):
            im = ax.imshow(arrays[key][z], origin='lower', vmin=0)
            fig.colorbar(im, ax=ax); ax.set(title=key, xlabel='x', ylabel='y')
        fig.suptitle(f'Raw DETR query assembly, z={z}; no overlap repair')
        fig.savefig(out / 'audit_slice.png', dpi=140); plt.close(fig)
    return summary


class SetMetrics:
    def __init__(self):
        self.n = self.tp = self.predicted = self.target = self.duplicates = 0
        self.required = self.covered = self.extra = self.union = self.overlap = self.overlapping_bricks = 0
        self.valid_models = self.exact_shapes = 0

    def update(self, bricks, targets, reference):
        m = set_metrics(bricks, targets)
        self.n += 1; self.tp += m['tp']; self.predicted += m['predicted']; self.target += m['target']; self.duplicates += m['duplicate_bricks']
        coverage = np.zeros((20,20,20), dtype=np.int32)
        regions = [(b['anchor_z'], slice(b['anchor_y'],b['anchor_y']+b['size_y']),
                    slice(b['anchor_x'],b['anchor_x']+b['size_x'])) for b in bricks]
        for r in regions: coverage[r] += 1
        occupied, overlap = coverage > 0, coverage > 1
        ref = np.asarray(reference).astype(bool)
        self.required += int(ref.sum()); self.covered += int((ref & occupied).sum())
        self.extra += int((~ref & occupied).sum()); self.union += int(occupied.sum())
        self.overlap += int(overlap.sum()); self.overlapping_bricks += sum(bool(overlap[r].any()) for r in regions)
        self.valid_models += int(not overlap.any()); self.exact_shapes += int(np.array_equal(ref, occupied))

    def compute(self):
        return dict(samples=self.n, exact_brick_precision=self.tp / max(1,self.predicted),
                    exact_brick_recall=self.tp / max(1,self.target),
                    exact_brick_f1=2*self.tp / max(1,self.predicted+self.target),
                    mean_predicted_bricks=self.predicted / max(1,self.n), mean_target_bricks=self.target / max(1,self.n),
                    duplicate_bricks=self.duplicates, occupancy_iou=self.covered / max(1,self.required+self.extra),
                    required_voxel_coverage=self.covered / max(1,self.required),
                    missing_required_voxels=self.required-self.covered, extra_voxels=self.extra,
                    overlapping_brick_count=self.overlapping_bricks,
                    overlapping_brick_fraction=self.overlapping_bricks / max(1,self.predicted),
                    overlap_voxel_count=self.overlap, overlap_voxel_fraction=self.overlap / max(1,self.union),
                    overlap_free_fraction=self.valid_models / max(1,self.n),
                    exact_shape_fraction=self.exact_shapes / max(1,self.n))


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, precision='fp32', threshold=.5,
                    max_batches=0, sample_out=None, save_samples=0, provenance=None):
    model.eval(); sums = {}; count = 0; saved = 0; meter = SetMetrics(); started = time.monotonic()
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches: break
        batch = move_batch(batch, device)
        with autocast(device, precision): pred = model(batch['input'])
        losses = criterion(pred, batch)
        n = batch['input'].shape[0]; count += n
        for key, value in losses.items():
            if not torch.isfinite(value): raise FloatingPointError(f'Nonfinite {key}')
            sums[key] = sums.get(key, 0.) + float(value) * n
        types = pred['type_logits'].float().cpu().numpy()
        anchors = pred['anchor_logits'].float().cpu().numpy()
        for j in range(n):
            bricks = decode_queries(types[j], anchors[j], threshold)
            reference = batch['occupancy'][j].cpu().numpy()
            meter.update(bricks, batch['targets'][j]['bricks'].cpu().numpy(), reference)
            if sample_out and saved < save_samples:
                raw = dict(input=batch['input'][j].cpu().numpy(), occupancy=reference,
                           type_logits=types[j], anchor_logits=anchors[j])
                export_sample(Path(sample_out)/f'sample_{saved:03d}', bricks, reference, raw,
                              {**(provenance or {}), 'structure_id':batch['structure_id'][j]}, threshold)
                saved += 1
    if not count: raise ValueError('No evaluation samples')
    result = {f'loss_{k}':v/count for k,v in sums.items()}
    for key, weight in criterion.weights.items(): result[f'weighted_loss_{key}'] = result[f'loss_{key}']*weight
    result['weighted_loss_auxiliary'] = result['loss_auxiliary']*criterion.auxiliary_weight
    result.update(meter.compute()); result['seconds'] = time.monotonic()-started
    return result

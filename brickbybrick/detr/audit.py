"""Infer one object with DETR and run the existing full geometry/connectivity audit."""
import argparse
import json
from pathlib import Path
import torch
from brickbybrick.viz.audit_checkpoint import load_array
from brickbybrick.common.brick_audit import voxel_grid
from brickbybrick.detr.dataset import BrickSetDataset
from brickbybrick.detr.geometry import decode_queries
from brickbybrick.detr.runtime import load_checkpoint, export_sample, resolve_device, autocast


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path)
    source.add_argument('--data', type=Path)
    p.add_argument('--input-key', default='input')
    p.add_argument('--reference-key', default=None)
    p.add_argument('--split', choices=['train','val','test'], default='test')
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--precision', choices=['fp32','bf16','fp16'], default='fp32')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--no-plot', action='store_true')
    a = p.parse_args()
    if a.index < 0 or a.threads < 1 or not 0 <= a.threshold <= 1: p.error('Invalid argument range')
    if a.out.exists() and any(a.out.iterdir()): raise FileExistsError('Choose a fresh audit directory')
    torch.set_num_threads(a.threads)
    device = resolve_device(a.device, a.precision)
    cp, model = load_checkpoint(a.checkpoint, device)
    structure_id = None
    if a.data:
        # Single-object inference does not use target bricks or require matching capacity.
        rows = [json.loads(s) for s in (a.data/f'{a.split}.jsonl').read_text().splitlines() if s]
        if a.index >= len(rows): p.error('Sample index exceeds split length')
        row = rows[a.index]; source_path = a.data/row['file']; structure_id = row['structure_id']
    else: source_path = a.input
    grid = voxel_grid(load_array(source_path, a.input_key))[:20,:20,:20]
    reference = grid if a.reference_key is None else voxel_grid(load_array(source_path, a.reference_key))[:20,:20,:20]
    x = torch.from_numpy(grid[None,None].astype('float32')).to(device)
    with torch.inference_mode(), autocast(device, a.precision): pred = model(x)
    types = pred['type_logits'][0].float().cpu().numpy()
    anchors = pred['anchor_logits'][0].float().cpu().numpy()
    bricks = decode_queries(types, anchors, a.threshold)
    raw = dict(input=grid[None], occupancy=reference, type_logits=types, anchor_logits=anchors)
    provenance = dict(checkpoint=str(a.checkpoint.resolve()), checkpoint_epoch=cp['next_epoch'],
                      source=str(source_path.resolve()), structure_id=structure_id,
                      required_occupancy=a.reference_key or a.input_key,
                      caveat='Stud connectivity is not a force-balance or buildability guarantee')
    summary = export_sample(a.out, bricks, reference, raw, provenance, a.threshold, not a.no_plot)
    print(json.dumps(summary, indent=2)); print(f'Reports and brick list: {a.out.resolve()}')


if __name__ == '__main__': main()

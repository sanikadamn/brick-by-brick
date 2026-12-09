"""Evaluate raw DETR brick sets on a complete validation/test split."""
import argparse
import json
from pathlib import Path
import torch
from brickbybrick.detr.dataset import make_loader
from brickbybrick.detr.losses import BrickSetLoss
from brickbybrick.detr.runtime import (load_checkpoint, data_fingerprint, evaluate_loader,
                          resolve_device, seed_all, ExperimentLogger)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['val','test'], default='test')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--max-batches', type=int, default=0)
    p.add_argument('--save-samples', type=int, default=3)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--precision', choices=['fp32','bf16','fp16'], default='bf16')
    p.add_argument('--wandb-mode', choices=['online','offline','disabled'], default='online')
    a = p.parse_args()
    if min(a.batch_size,a.threads) < 1 or min(a.workers,a.max_batches,a.save_samples) < 0 or not 0 <= a.threshold <= 1:
        p.error('Invalid argument range')
    if a.out.exists() and any(a.out.iterdir()): raise FileExistsError('Choose a new evaluation directory')
    torch.set_num_threads(a.threads)
    device = resolve_device(a.device, a.precision)
    cp, model = load_checkpoint(a.checkpoint, device)
    fingerprint, _ = data_fingerprint(a.data)
    if fingerprint != cp['data_fingerprint']: raise ValueError('Dataset differs from training checkpoint')
    seed_all(cp['config']['seed'])
    loader = make_loader(a.data, a.split, cp['model_config']['num_queries'], a.batch_size, a.workers, cp['config']['seed'])
    criterion = BrickSetLoss(**cp['loss_config']).to(device)
    a.out.mkdir(parents=True, exist_ok=True)
    provenance = dict(checkpoint=str(a.checkpoint.resolve()), checkpoint_epoch=cp['next_epoch'], split=a.split,
                      threshold=a.threshold, partial_evaluation=bool(a.max_batches and a.max_batches < len(loader)),
                      data_fingerprint=fingerprint, training_was_limited=bool(cp['config']['max_train_batches'] or cp['config']['max_val_batches']))
    logger = ExperimentLogger({**cp['config'], **provenance, 'wandb_mode':a.wandb_mode}, a.out, job_type=f'eval-{a.split}')
    try:
        result = evaluate_loader(model, loader, criterion, device, a.precision, a.threshold, a.max_batches,
                                 a.out/'samples', a.save_samples, provenance)
        (a.out/'metrics.json').write_text(json.dumps({**result, **provenance}, indent=2, allow_nan=False))
        logger.log({f'{a.split}/{k}':v for k,v in result.items()})
        logger.summary(result); logger.images(sorted((a.out/'samples').glob('*/audit_slice.png')), cp['next_epoch'])
        print(json.dumps({**result, **provenance}, indent=2))
    except BaseException:
        logger.finish(exit_code=1); raise
    else: logger.finish()


if __name__ == '__main__': main()

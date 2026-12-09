"""Train or fine-tune the joint85 U-Net with the constraint-aware structural loss.

Same model class and checkpoint format as train_joint.py, so every joint85 tool
loads the result. See STRUCTURAL_LOSS.md for the terms. Typical use is a short
fine-tune of a trained joint85 checkpoint (--init-from); without it the model
starts from random weights.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from brickbybrick.joint.augment import augment_batch
from brickbybrick.joint.dataset import make_loader
from brickbybrick.joint.metrics import JointMetrics
from brickbybrick.joint.model import JointBrickUNet
from brickbybrick.joint.runtime import (ExperimentLogger, append_json, autocast, data_fingerprint, move_batch,
                           resolve_device, save_checkpoint, seed_all)
from brickbybrick.structural.losses import StructuralJointLoss, masked_votes, summarise_hard

LOSS_KEYS = ('occupancy_weight', 'joint_weight', 'overlap_weight', 'cover_weight', 'connectivity_weight',
             'stability_weight', 'overlap_form', 'occupancy_pos_weight', 'eps',
             'connectivity_cap', 'connectivity_iterations')


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='/opt/dlami/nvme/brick-by-brick/prepared')
    p.add_argument('--run-dir', default=None)
    p.add_argument('--run-name', default='brick-structural')
    p.add_argument('--init-from', type=Path, help='joint85 checkpoint whose weights start the run')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--base-channels', type=int, default=32)
    p.add_argument('--blocks-per-stage', type=int, default=2)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--min-lr', type=float, default=1e-6)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--occupancy-weight', type=float, default=1.)
    p.add_argument('--joint-weight', type=float, default=0., help='Cross-entropy to the reference layout')
    p.add_argument('--overlap-weight', type=float, default=1.)
    p.add_argument('--cover-weight', type=float, default=5.)
    p.add_argument('--connectivity-weight', type=float, default=1.)
    p.add_argument('--stability-weight', type=float, default=.5)
    p.add_argument('--overlap-form', choices=['nll', 'brick', 'expected'], default='nll',
                   help='nll: exact likelihood that no foreign brick lands on a voxel; brick and expected are ablations')
    p.add_argument('--preference-final-scale', type=float, default=1.,
                   help='The stability and size weights are multiplied by a factor that falls linearly from 1 '
                        'at the first step to this value at the last, so the hard constraints decide the end')
    p.add_argument('--occupancy-pos-weight', type=float, default=1.)
    p.add_argument('--eps', type=float, default=1e-6, help='Unit of the log terms: an event of probability eps costs 1')
    p.add_argument('--connectivity-cap', type=float, default=4.)
    p.add_argument('--connectivity-iterations', type=int, default=128,
                   help='Upper bound on path length in voxels; the search stops early once it has converged')
    p.add_argument('--select-metric', default='pipeline_invalid_structures',
                   help='Validation key that picks best.pt, lower is better (for example hard_violations_per_voxel)')
    p.add_argument('--accumulation-steps', type=int, default=1)
    p.add_argument('--grad-clip', type=float, default=1.)
    p.add_argument('--augment-xy', action='store_true',
                   help='Random rotation or mirror of the horizontal plane per training sample (D4)')
    p.add_argument('--drop-probability', type=float, default=0.)
    p.add_argument('--add-probability', type=float, default=0.)
    p.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--patience', type=int, default=0, help='Early-stop patience; 0 disables')
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--max-train-batches', type=int, default=0, help='Batches per epoch (a fresh random subset each epoch); 0 uses all')
    p.add_argument('--max-val-batches', type=int, default=0, help='0 uses all')
    p.add_argument('--pipeline-val-batches', type=int, default=0,
                   help='Validation batches on which to run the real decode+repair+audit; 0 uses all')
    p.add_argument('--resume', type=Path)
    p.add_argument('--wandb-project', default='brick-by-brick')
    p.add_argument('--wandb-entity', default=None)
    p.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='online')
    return p


def pipeline_stats(logits, shape, geometry):
    """Run the real decode + repair + audit on one batch and return summed per-structure flags.

    Two decoders. The deployed one (keys without a prefix) takes the plain argmax vote of each voxel
    and repairs overlaps with shrink_bricks: it benefits directly when the loss lowers raw overlap,
    because fewer overlaps mean fewer gaps after shrinking. The masked one (mask_*) votes only for
    bricks inside the input shape and fills the cells a shrunk brick keeps, so it always covers the
    shape exactly and overlap-free; its 'valid' is an upper bound that sees only grounding. Matches
    baselines/evaluate_packers.py (plain, and with --mask-votes --fill-gaps). best.pt is selected on
    the deployed pipeline, so a drift that the masked decoder would hide still counts against it.
    """
    import numpy as np
    from brickbybrick.common.brick_audit import audit_bricks, decode_votes
    from brickbybrick.joint.encoding import decode_joint
    from brickbybrick.common.shrink_bricks import shrink_bricks
    plain = logits.float()[:, :, :20, :20, :20].argmax(1).cpu().numpy()
    masked = masked_votes(logits.float(), shape, geometry).cpu().numpy()
    occ = shape[:, :20, :20, :20].cpu().numpy().astype(np.uint8)
    out = dict(structures=float(len(plain)), complete=0., grounded=0., valid=0., bricks=0.,
               mask_grounded=0., mask_valid=0., mask_bricks=0.)
    for pv, mv, o in zip(plain, masked, occ):
        t, off = decode_joint(pv)
        s = audit_bricks(shrink_bricks(decode_votes(o.astype(float), t, off)[0])[0], o)[0]
        complete = s['missing_required_voxels'] == 0 and s['extra_voxels_outside_reference'] == 0
        grounded = s['bricks_without_path_to_baseplate'] == 0
        out['complete'] += complete
        out['grounded'] += grounded
        out['valid'] += complete and grounded and s['overlap_voxel_count'] == 0
        out['bricks'] += s['brick_count']
        t, off = decode_joint(mv)
        ms = audit_bricks(shrink_bricks(decode_votes(o.astype(float), t, off)[0], fill=True)[0], o)[0]
        out['mask_grounded'] += ms['bricks_without_path_to_baseplate'] == 0
        out['mask_valid'] += ms['bricks_without_path_to_baseplate'] == 0      # mask+fill is always a complete overlap-free cover
        out['mask_bricks'] += ms['brick_count']
    return out


@torch.no_grad()
def evaluate(model, loader, criterion, device, precision, max_batches=0, pipeline_batches=0, geometry=None):
    """Mean losses, reference-agreement metrics, the hard-vote rates and the real-pipeline rates."""
    model.eval()
    meter = JointMetrics()
    sums, hard, pipe, count = {}, {}, {}, 0
    start = time.monotonic()
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = move_batch(batch, device)
        with autocast(device, precision):
            pred = model(batch['input'])
        losses = criterion(pred, batch)
        n = batch['input'].shape[0]
        count += n
        for key, value in losses.items():
            if not torch.isfinite(value):
                raise FloatingPointError(f'Nonfinite evaluation loss: {key}')
            sums[key] = sums.get(key, 0.) + float(value) * n
        for key, value in criterion.hard_metrics(pred, batch).items():
            hard[key] = hard.get(key, 0.) + value
        if geometry is not None and (not pipeline_batches or i < pipeline_batches):
            for key, value in pipeline_stats(pred['joint_logits'], batch['occupancy'][:, 0] > .5, geometry).items():
                pipe[key] = pipe.get(key, 0.) + value
        meter.update(pred, batch)
    if not count:
        raise ValueError('Empty evaluation loader')
    result = {f'loss_{k}': v / count for k, v in sums.items()}
    result.update(summarise_hard(hard))
    result['hard_violations_per_voxel'] = (result['hard_overlapped_voxel_fraction']
                                           + result['hard_infeasible_votes_per_voxel']
                                           + result['hard_ungrounded_voxel_fraction'])
    if pipe:
        m = max(pipe['structures'], 1.)
        result.update(pipeline_structures=pipe['structures'],
                      pipeline_complete_structures=pipe['complete'] / m,
                      pipeline_grounded_structures=pipe['grounded'] / m,
                      pipeline_valid_structures=pipe['valid'] / m,
                      pipeline_invalid_structures=1 - pipe['valid'] / m,
                      pipeline_bricks_per_structure=pipe['bricks'] / m,
                      pipeline_mask_grounded_structures=pipe['mask_grounded'] / m,
                      pipeline_mask_valid_structures=pipe['mask_valid'] / m,
                      pipeline_mask_bricks_per_structure=pipe['mask_bricks'] / m)
    result.update(meter.compute())
    result['seconds'] = time.monotonic() - start
    for k, w in criterion.weights.items():
        result[f'weighted_loss_{k}'] = result[f'loss_{k}'] * w
    return result


def describe(result):
    return (f"loss={result['loss_total']:.4f} overlapped={result['hard_overlapped_voxel_fraction']:.4f} "
            f"foreign/voxel={result['hard_foreign_claims_per_voxel']:.4f} "
            f"infeasible={result['hard_infeasible_votes_per_voxel']:.4f} "
            f"ungrounded={result['hard_ungrounded_voxel_fraction']:.4f} "
            f"unbridged={result['hard_unbridged_pair_fraction']:.4f} "
            f"bricks={result['hard_bricks_per_structure']:.1f} "
            f"overlap-free={100 * result['hard_overlap_free_structures']:.1f}% "
            f"grounded={100 * result['hard_grounded_structures']:.1f}% "
            f"reference acc={result['joint_class_accuracy_fg']:.3f}"
            + (f" | PIPELINE valid={100 * result['pipeline_valid_structures']:.1f}% "
               f"(complete={100 * result['pipeline_complete_structures']:.1f}% "
               f"grounded={100 * result['pipeline_grounded_structures']:.1f}% "
               f"bricks={result['pipeline_bricks_per_structure']:.1f}) "
               f"mask+fill valid={100 * result['pipeline_mask_valid_structures']:.1f}%"
               if 'pipeline_valid_structures' in result else ''))


def main():
    cli = parser().parse_args()
    cfg = vars(cli).copy()
    checkpoint = None
    if cli.resume:
        checkpoint = torch.load(cli.resume, map_location='cpu', weights_only=False)
        if checkpoint.get('objective') != 'structural_v1':
            raise ValueError('Resume needs a checkpoint written by train_structural.py; use --init-from to warm start')
        cfg = dict(checkpoint['config'])
        for key in ('data', 'device', 'workers', 'threads', 'wandb_mode'):
            cfg[key] = getattr(cli, key)
        out = cli.resume.resolve().parent
        if cli.run_dir and Path(cli.run_dir).resolve() != out:
            raise ValueError('Resume in the original checkpoint directory; --run-dir must match')
        print('Restoring model, losses, optimizer, scheduler and epoch plan from checkpoint.', flush=True)
    else:
        out = Path(cli.run_dir or f'runs/{cli.run_name}').resolve()
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Run directory exists; choose another or --resume last.pt')
    cfg['representation'] = 'joint85_v1'
    cfg['objective'] = 'structural_v1'
    cfg['run_dir'] = str(out)
    cfg['data'] = str(Path(cfg['data']).resolve())
    cfg.pop('resume', None)
    cfg['init_from'] = str(cfg['init_from']) if cfg.get('init_from') else None
    for key in ('epochs', 'batch_size', 'threads', 'base_channels', 'blocks_per_stage', 'accumulation_steps', 'log_every'):
        if cfg[key] < 1:
            raise ValueError(f'{key} must be positive')
    for key in ('workers', 'max_train_batches', 'max_val_batches', 'patience'):
        if cfg[key] < 0:
            raise ValueError(f'{key} must be nonnegative')
    if not 0 < cfg['min_lr'] <= cfg['lr'] or cfg['weight_decay'] < 0 or cfg['grad_clip'] <= 0:
        raise ValueError('Invalid optimizer settings')
    if not 0 <= cfg['preference_final_scale'] <= 1:
        raise ValueError('preference_final_scale must be in [0, 1]')
    fingerprint, metadata = data_fingerprint(cfg['data'])
    if not metadata['counts']['train'] or not metadata['counts']['val']:
        raise ValueError('Training requires nonempty train AND val splits. Do not substitute test for val.')
    if checkpoint and checkpoint['data_fingerprint'] != fingerprint:
        raise ValueError('Prepared-data metadata/manifests differ from the checkpoint')
    torch.set_num_threads(cfg['threads'])
    seed_all(cfg['seed'])
    device = resolve_device(cfg['device'], cfg['precision'])
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model_config = {k: cfg[k] for k in ('base_channels', 'blocks_per_stage', 'dropout')}
    initial = None
    if checkpoint:
        model_config = dict(checkpoint['model_config'])
    elif cfg['init_from']:
        initial = torch.load(cfg['init_from'], map_location='cpu', weights_only=False)
        if initial.get('representation') != 'joint85_v1':
            raise ValueError('--init-from needs a joint85 checkpoint')
        # The architecture comes from the checkpoint; only dropout may be changed.
        model_config = {**initial['model_config'], 'dropout': cfg['dropout']}
        cfg['init_sha256'] = hashlib.sha256(Path(cfg['init_from']).read_bytes()).hexdigest()
        for key in ('base_channels', 'blocks_per_stage'):
            cfg[key] = model_config[key]
    model = JointBrickUNet(**model_config).to(device)
    if initial:
        model.load_state_dict(initial['model'])
    loss_config = {k: cfg[k] for k in LOSS_KEYS}
    criterion = StructuralJointLoss(**loss_config).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=cfg['min_lr'])
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and cfg['precision'] == 'fp16'))
    start_epoch = 0
    global_step = 0
    best = math.inf
    best_epoch = -1
    bad_epochs = 0
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint['next_epoch']
        global_step = checkpoint['global_step']
        best = checkpoint['best_val']
        best_epoch = checkpoint['best_epoch']
        bad_epochs = checkpoint['bad_epochs']
    out.mkdir(parents=True, exist_ok=True)
    if start_epoch >= cfg['epochs']:
        print('Training plan already complete; evaluate best.pt.')
        return
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    parameter_count = sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(device=str(device), parameters=parameter_count, model=model_config, losses=loss_config,
                          init_from=cfg['init_from'], select_metric=cfg['select_metric'],
                          grid=metadata['grid'], counts=metadata['counts']), indent=2), flush=True)
    logger = ExperimentLogger({**cfg, 'parameters': parameter_count, 'data_fingerprint': fingerprint}, out,
                              resume_id=checkpoint.get('wandb_id') if checkpoint else None)

    def state(next_epoch):
        # loss_config keeps the JointVoxelLoss signature so evaluate_joint.py can load the checkpoint.
        return dict(representation='joint85_v1', objective='structural_v1', format_version=1, config=cfg,
                    model_config=model_config, structural_config=loss_config,
                    loss_config=dict(occupancy_weight=cfg['occupancy_weight'], joint_weight=cfg['joint_weight'],
                                     type_aux_weight=0., occupancy_pos_weight=cfg['occupancy_pos_weight']),
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                    next_epoch=next_epoch, global_step=global_step, best_val=best, best_epoch=best_epoch,
                    bad_epochs=bad_epochs, data_fingerprint=fingerprint, wandb_id=logger.id,
                    torch_version=str(torch.__version__))

    try:
        val_loader = make_loader(cfg['data'], 'val', cfg['batch_size'], cfg['workers'], cfg['seed'])
        if start_epoch == 0:
            # The starting point, on the same validation set and with the same metrics as every epoch.
            val = evaluate(model, val_loader, criterion, device, cfg['precision'], cfg['max_val_batches'],
                           cfg['pipeline_val_batches'], criterion.geometry)
            if cfg['select_metric'] not in val:
                raise ValueError(f"Unknown --select-metric; choose one of {sorted(val)}")
            append_json(out / 'metrics.jsonl', {'epoch': 0, 'optimizer_step': 0, **{f'val/{k}': v for k, v in val.items()}})
            print(f'Epoch 0 (start): {describe(val)}', flush=True)
            if initial:
                best = val[cfg['select_metric']]
                best_epoch = 0
                save_checkpoint(out / 'best.pt', state(0))
        for epoch in range(start_epoch, cfg['epochs']):
            seed_all(cfg['seed'] + epoch)
            loader = make_loader(cfg['data'], 'train', cfg['batch_size'], cfg['workers'], cfg['seed'] + epoch,
                                 drop_probability=cfg['drop_probability'], add_probability=cfg['add_probability'])
            batches = min(len(loader), cfg['max_train_batches']) if cfg['max_train_batches'] else len(loader)
            epoch_samples = min(len(loader.dataset), batches * cfg['batch_size'])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sums, count, started = {}, 0, time.monotonic()
            symmetry_rng = torch.Generator().manual_seed(cfg['seed'] + epoch)
            epoch_lr = optimizer.param_groups[0]['lr']
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            for i, batch in enumerate(loader):
                if i >= batches:
                    break
                batch = move_batch(batch, device)
                if cfg.get('augment_xy'):
                    batch = augment_batch(batch, symmetry_rng)
                n = batch['input'].shape[0]
                with autocast(device, cfg['precision']):
                    pred = model(batch['input'])
                # Validation always uses the full weights, so loss_total stays comparable across epochs.
                progress = (epoch * batches + i) / max(cfg['epochs'] * batches - 1, 1)
                preference = 1 + (cfg['preference_final_scale'] - 1) * progress
                losses = criterion(pred, batch, scale=dict(stability=preference))
                if not torch.isfinite(losses['total']):
                    raise FloatingPointError('Nonfinite training loss')
                group_start = (i // cfg['accumulation_steps']) * cfg['accumulation_steps']
                group_samples = min(cfg['accumulation_steps'] * cfg['batch_size'],
                                    epoch_samples - group_start * cfg['batch_size'])
                scaler.scale(losses['total'] * (n / group_samples)).backward()
                count += n
                for key, value in losses.items():
                    sums[key] = sums.get(key, 0.) + float(value.detach()) * n
                if (i + 1) % cfg['accumulation_steps'] == 0 or i + 1 == batches:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'],
                                                               error_if_nonfinite=not scaler.is_enabled())
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() < old_scale:
                        print('FP16 overflow: optimizer update skipped and scale reduced.', flush=True)
                        continue
                    global_step += 1
                    if global_step % cfg['log_every'] == 0 or i + 1 == batches:
                        values = {f'train_step/loss_{k}': float(v.detach()) for k, v in losses.items()}
                        values.update(optimizer_step=global_step, epoch=epoch + 1,
                                      **{'train_step/lr': epoch_lr, 'train_step/grad_norm': float(grad_norm)})
                        logger.log(values)
                        print(f'Epoch {epoch + 1}/{cfg["epochs"]} batch {i + 1}/{batches} '
                              + ' '.join(f'{k}={float(v.detach()):.4f}' for k, v in losses.items()
                                         if k in ('total', 'overlap', 'cover', 'connectivity', 'stability', 'joint'))
                              + f' grad={float(grad_norm):.2f}', flush=True)
            train = {f'loss_{k}': v / count for k, v in sums.items()}
            train['seconds'] = time.monotonic() - started
            train['lr'] = epoch_lr
            train['preference_scale'] = 1 + (cfg['preference_final_scale'] - 1) * (epoch * batches) / max(cfg['epochs'] * batches - 1, 1)
            train['samples_per_second'] = count / train['seconds']
            if device.type == 'cuda':
                train['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
            val = evaluate(model, val_loader, criterion, device, cfg['precision'], cfg['max_val_batches'],
                           cfg['pipeline_val_batches'], criterion.geometry)
            improved = val[cfg['select_metric']] < best
            if improved:
                best, best_epoch, bad_epochs = val[cfg['select_metric']], epoch + 1, 0
            else:
                bad_epochs += 1
            scheduler.step()
            if improved:
                save_checkpoint(out / 'best.pt', state(epoch + 1))
            save_checkpoint(out / 'last.pt', state(epoch + 1))
            record = {'epoch': epoch + 1, 'optimizer_step': global_step,
                      **{f'train/{k}': v for k, v in train.items()}, **{f'val/{k}': v for k, v in val.items()}}
            append_json(out / 'metrics.jsonl', record)
            logger.log(record)
            logger.summary({'best_val': best, 'best_epoch': best_epoch})
            print(f'Epoch {epoch + 1}: {describe(val)} | train {train["seconds"]:.0f}s'
                  + (' | best' if improved else ''), flush=True)
            if cfg['patience'] and bad_epochs >= cfg['patience']:
                print('Validation early stopping.', flush=True)
                break
    except BaseException:
        logger.finish(exit_code=1)
        raise
    else:
        logger.finish()
    print(f'Best epoch {best_epoch}: {cfg["select_metric"]}={best:.5f}. Checkpoints in {out}', flush=True)


if __name__ == '__main__':
    main()

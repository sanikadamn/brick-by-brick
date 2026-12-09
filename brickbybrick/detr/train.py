"""Train the parallel brick-set model while preserving all existing baselines."""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from brickbybrick.core import FOOTPRINTS
from brickbybrick.detr.geometry import VERSION
from brickbybrick.detr.dataset import make_loader, choose_queries
from brickbybrick.detr.model import BrickDETR
from brickbybrick.detr.losses import BrickSetLoss
from brickbybrick.detr.runtime import (ExperimentLogger, append_json, autocast, data_fingerprint,
                          evaluate_loader, move_batch, resolve_device, save_checkpoint, seed_all)

MODEL_KEYS = ('num_queries','base_channels','hidden_dim','decoder_layers','heads','dropout','blocks_per_stage')
LOSS_KEYS = ('type_weight','anchor_weight','geometry_weight','overlap_weight','coverage_weight',
             'no_object_weight','auxiliary_weight','match_type_cost','match_anchor_cost','temperature','mask_chunk')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default=None)
    p.add_argument('--run-dir', default=None)
    p.add_argument('--run-name', default='brick_detr_v1')
    for flag, default in [('epochs',100),('batch-size',4),('workers',2),('threads',2),('num-queries',0),
                          ('base-channels',32),('hidden-dim',128),('decoder-layers',4),('heads',8),
                          ('blocks-per-stage',2),('warmup-epochs',5),('patience',20),('accumulation-steps',1),
                          ('seed',42),('log-every',20),('visualize-every',5),('save-samples',3),
                          ('max-train-batches',0),('max-val-batches',0),('mask-chunk',32)]:
        p.add_argument('--'+flag, type=int, default=default)
    for flag, default in [('dropout',.1),('lr',1e-4),('min-lr',1e-6),('weight-decay',1e-3),('grad-clip',1.),
                          ('type-weight',1.),('anchor-weight',2.),('geometry-weight',1.),('overlap-weight',0.),
                          ('coverage-weight',0.),('no-object-weight',.1),('auxiliary-weight',.5),
                          ('match-type-cost',1.),('match-anchor-cost',2.),('temperature',.2),
                          ('threshold',.5),('drop-probability',0.),('add-probability',0.)]:
        p.add_argument('--'+flag, type=float, default=default)
    p.add_argument('--augment-xy', action='store_true')
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    p.add_argument('--precision', choices=['fp32','bf16','fp16'], default='bf16')
    p.add_argument('--resume', type=Path)
    p.add_argument('--init-from', type=Path, default=None,
                   help='Warm-start model weights only from this checkpoint (fresh optimizer/schedule/epoch plan)')
    p.add_argument('--wandb-project', default='brick-by-brick')
    p.add_argument('--wandb-entity', default=None)
    p.add_argument('--wandb-mode', choices=['online','offline','disabled'], default='online')
    p.add_argument('--log-checkpoint', action='store_true')
    return p


def main():
    cli = parser().parse_args()
    cfg = vars(cli).copy(); cp = None
    if cli.resume:
        cp = torch.load(cli.resume, map_location='cpu', weights_only=False)
        if cp.get('representation') != VERSION: raise ValueError('Resume requires a DETR checkpoint')
        cfg = dict(cp['config'])
        for key in ('device','precision','workers','threads','wandb_mode','log_checkpoint'):
            cfg[key] = getattr(cli, key)
        if cli.data is not None: cfg['data'] = cli.data
        out = cli.resume.resolve().parent
        if cli.run_dir and Path(cli.run_dir).resolve() != out: raise ValueError('Resume in original run directory')
        if not (out/'best.pt').is_file(): raise ValueError('Resume requires sibling best.pt')
        print('Resume restores architecture, loss weights, optimizer and original epoch plan.', flush=True)
    else:
        if not cli.data: raise ValueError('--data is required for a new run')
        out = Path(cli.run_dir or f'runs/{cli.run_name}').resolve()
        if out.exists() and any(out.iterdir()): raise FileExistsError('Use a new run directory or --resume last.pt')
    init_from = cfg.pop('init_from', None)
    cfg.pop('resume', None); cfg['data'] = str(Path(cfg['data']).resolve()); cfg['run_dir'] = str(out)
    for key in ('epochs','batch_size','threads','base_channels','hidden_dim','decoder_layers','heads',
                'blocks_per_stage','accumulation_steps','log_every','mask_chunk'):
        if cfg[key] < 1: raise ValueError(f'{key} must be positive')
    for key in ('workers','num_queries','warmup_epochs','patience','visualize_every','save_samples','max_train_batches','max_val_batches'):
        if cfg[key] < 0: raise ValueError(f'{key} must be nonnegative')
    if not 0 < cfg['min_lr'] <= cfg['lr'] or cfg['weight_decay'] < 0 or cfg['grad_clip'] <= 0:
        raise ValueError('Invalid optimizer settings')
    if not 0 <= cfg['threshold'] <= 1: raise ValueError('Invalid confidence threshold')
    for key, value in cfg.items():
        if isinstance(value, float) and not math.isfinite(value): raise ValueError(f'Nonfinite {key}')
    fingerprint, metadata = data_fingerprint(cfg['data'])
    if cp and cp['data_fingerprint'] != fingerprint: raise ValueError('Dataset fingerprint differs from checkpoint')
    if cp and cp['footprints'] != [list(p) for p in FOOTPRINTS]: raise ValueError('Brick vocabulary differs')
    cfg['num_queries'] = choose_queries(cfg['data'], cfg['num_queries'])
    torch.set_num_threads(cfg['threads']); seed_all(cfg['seed'])
    device = resolve_device(cfg['device'], cfg['precision'])
    model_config = {k: cfg[k] for k in MODEL_KEYS}
    loss_config = {k: cfg[k] for k in LOSS_KEYS}
    model = BrickDETR(**model_config).to(device)
    if init_from and not cp:
        w = torch.load(init_from, map_location='cpu', weights_only=False)
        model.load_state_dict(w['model'])
        print(f'Warm-started model weights from {init_from} (fresh optimizer/schedule/epoch plan)', flush=True)
    criterion = BrickSetLoss(**loss_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    def lr_multiplier(epoch):
        warmup = min(cfg['warmup_epochs'], cfg['epochs'])
        if epoch < warmup: return (epoch + 1) / warmup
        progress = min(1., (epoch - warmup) / max(1, cfg['epochs'] - warmup - 1))
        minimum = cfg['min_lr'] / cfg['lr']
        return minimum + (1-minimum) * .5 * (1+math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and cfg['precision'] == 'fp16')
    start_epoch, global_step, best, best_epoch, bad_epochs = 0, 0, math.inf, 0, 0
    if cp:
        model.load_state_dict(cp['model']); optimizer.load_state_dict(cp['optimizer'])
        scheduler.load_state_dict(cp['scheduler']); scaler.load_state_dict(cp['scaler'])
        start_epoch, global_step = cp['next_epoch'], cp['global_step']
        best, best_epoch, bad_epochs = cp['best_val'], cp['best_epoch'], cp['bad_epochs']
    val_loader = make_loader(cfg['data'], 'val', cfg['num_queries'], cfg['batch_size'], cfg['workers'], cfg['seed'])
    if start_epoch >= cfg['epochs']:
        print('Training plan complete. Evaluate best.pt.'); return
    out.mkdir(parents=True, exist_ok=True)
    (out/'config.json').write_text(json.dumps(cfg, indent=2))
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(model=model_config, losses=loss_config, parameters=parameters, device=str(device), counts=metadata['counts']), indent=2), flush=True)
    logger = ExperimentLogger({**cfg,'parameters':parameters,'data_fingerprint':fingerprint}, out,
                              resume_id=cp.get('wandb_id') if cp else None)
    try:
        for epoch in range(start_epoch, cfg['epochs']):
            seed_all(cfg['seed']+epoch)
            loader = make_loader(cfg['data'], 'train', cfg['num_queries'], cfg['batch_size'], cfg['workers'],
                                 cfg['seed']+epoch, augment_xy=cfg['augment_xy'],
                                 drop_probability=cfg['drop_probability'], add_probability=cfg['add_probability'])
            batches = min(len(loader), cfg['max_train_batches']) if cfg['max_train_batches'] else len(loader)
            epoch_samples = min(len(loader.dataset), batches*cfg['batch_size'])
            model.train(); optimizer.zero_grad(set_to_none=True)
            sums, count = {}, 0; started = time.monotonic(); epoch_lr = optimizer.param_groups[0]['lr']
            if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
            for index, batch in enumerate(loader):
                if index >= batches: break
                batch = move_batch(batch, device); n = batch['input'].shape[0]
                with autocast(device, cfg['precision']): pred = model(batch['input'])
                losses = criterion(pred, batch)
                if not torch.isfinite(losses['total']): raise FloatingPointError('Nonfinite training loss')
                group_start = (index//cfg['accumulation_steps'])*cfg['accumulation_steps']
                group_samples = min(cfg['accumulation_steps']*cfg['batch_size'], epoch_samples-group_start*cfg['batch_size'])
                scaler.scale(losses['total']*(n/group_samples)).backward()
                count += n
                for key, value in losses.items(): sums[key] = sums.get(key, 0.) + float(value.detach())*n
                if (index+1)%cfg['accumulation_steps'] == 0 or index+1 == batches:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=not scaler.is_enabled())
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() < old_scale:
                        print('FP16 overflow: skipped optimizer update.', flush=True); continue
                    global_step += 1
                    if global_step%cfg['log_every'] == 0 or index+1 == batches:
                        logger.log(dict(epoch=epoch+1, optimizer_step=global_step,
                                        **{f'train_step/loss_{k}':float(v.detach()) for k,v in losses.items()},
                                        **{'train_step/grad_norm':float(norm),'train_step/lr':epoch_lr}))
                        print(f'Epoch {epoch+1} batch {index+1}/{batches}: loss={float(losses["total"].detach()):.4f}', flush=True)
            train = {f'loss_{k}':v/count for k,v in sums.items()}
            for k,w in criterion.weights.items(): train[f'weighted_loss_{k}'] = train[f'loss_{k}']*w
            train['weighted_loss_auxiliary'] = train['loss_auxiliary']*criterion.auxiliary_weight
            train.update(samples=count, seconds=time.monotonic()-started, lr=epoch_lr)
            if device.type == 'cuda': train['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated(device)/2**30
            visualize = cfg['visualize_every'] and (epoch == 0 or (epoch+1)%cfg['visualize_every'] == 0)
            samples = out/'predictions'/f'epoch_{epoch+1:03d}_{time.time_ns()}' if visualize else None
            val = evaluate_loader(model, val_loader, criterion, device, cfg['precision'], cfg['threshold'],
                                  cfg['max_val_batches'], samples, cfg['save_samples'], dict(epoch=epoch+1))
            improved = val['loss_total'] < best
            if improved: best, best_epoch, bad_epochs = val['loss_total'], epoch+1, 0
            else: bad_epochs += 1
            scheduler.step()
            state = dict(representation=VERSION, footprints=[list(t) for t in FOOTPRINTS], config=cfg,
                         model_config=model_config, loss_config=loss_config, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         next_epoch=epoch+1, global_step=global_step, best_val=best, best_epoch=best_epoch,
                         bad_epochs=bad_epochs, data_fingerprint=fingerprint, wandb_id=logger.id, torch_version=str(torch.__version__))
            if improved: save_checkpoint(out/'best.pt', state)
            save_checkpoint(out/'last.pt', state)
            record = dict(epoch=epoch+1, optimizer_step=global_step,
                          **{f'train/{k}':v for k,v in train.items()}, **{f'val/{k}':v for k,v in val.items()})
            append_json(out/'metrics.jsonl', record); logger.log(record)
            logger.summary(dict(best_val_loss=best, best_epoch=best_epoch))
            if samples: logger.images(sorted(samples.glob('*/audit_slice.png')), epoch+1)
            print(f'Epoch {epoch+1}: val={val["loss_total"]:.4f}, brick F1={val["exact_brick_f1"]:.3f}, '
                  f'coverage={val["required_voxel_coverage"]:.3f}, overlap fraction={val["overlap_voxel_fraction"]:.3f}', flush=True)
            if cfg['patience'] and bad_epochs >= cfg['patience']:
                print('Validation early stopping.'); break
        if cfg['log_checkpoint']:
            # Use a DETR-specific artifact name rather than baseline logger's UNet name.
            if logger.run:
                artifact = logger.wandb.Artifact(f'brick-detr-{logger.id}', type='model')
                artifact.add_file(str(out/'best.pt')); logger.run.log_artifact(artifact, aliases=['best'])
    except BaseException:
        logger.finish(exit_code=1); raise
    else: logger.finish()


if __name__ == '__main__': main()

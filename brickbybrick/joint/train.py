"""Single-GPU joint-assignment training and W&B integration."""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from brickbybrick.joint.dataset import make_loader
from brickbybrick.joint.losses import JointVoxelLoss as WeightedVoxelLoss
from brickbybrick.joint.metrics import JointMetrics as VoxelMetrics
from brickbybrick.joint.model import JointBrickUNet as BrickUNet
from brickbybrick.joint.plots import export_predictions
from brickbybrick.joint.runtime import (ExperimentLogger,append_json,autocast,data_fingerprint,
    evaluate_loader,move_batch,resolve_device,save_checkpoint,seed_all)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='/opt/dlami/nvme/brick-by-brick/prepared')
    p.add_argument('--run-dir',default=None)
    p.add_argument('--run-name',default='brick-joint85')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--base-channels',type=int,default=32)
    p.add_argument('--blocks-per-stage',type=int,default=2)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--min-lr',type=float,default=1e-6)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--occupancy-weight',type=float,default=.1)
    p.add_argument('--joint-weight',type=float,default=1.)
    p.add_argument('--type-aux-weight',type=float,default=0.)
    p.add_argument('--occupancy-pos-weight',type=float,default=1.)
    p.add_argument('--accumulation-steps',type=int,default=1)
    p.add_argument('--grad-clip',type=float,default=1.)
    p.add_argument('--drop-probability',type=float,default=0.)
    p.add_argument('--add-probability',type=float,default=0.)
    p.add_argument('--precision',choices=['bf16','fp16','fp32'],default='bf16')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--patience',type=int,default=10,help='Early-stop patience; 0 disables')
    p.add_argument('--log-every',type=int,default=20)
    p.add_argument('--visualize-every',type=int,default=5)
    p.add_argument('--max-train-batches',type=int,default=0,help='Smoke tests only; 0 uses all')
    p.add_argument('--max-val-batches',type=int,default=0,help='Smoke tests only; 0 uses all')
    p.add_argument('--resume',type=Path)
    p.add_argument('--wandb-project',default='brick-by-brick')
    p.add_argument('--wandb-entity',default=None)
    p.add_argument('--wandb-mode',choices=['online','offline','disabled'],default='online')
    p.add_argument('--log-checkpoint',action='store_true',help='Upload best.pt as a W&B artifact')
    return p


def main():
    cli=parser().parse_args();cfg=vars(cli).copy();checkpoint=None
    if cli.resume:
        checkpoint=torch.load(cli.resume,map_location='cpu',weights_only=False)
        cfg=dict(checkpoint['config'])
        # Reuse the original optimization plan; changing it is a separate experiment.
        for key in ('data','device','workers','threads','wandb_mode','log_checkpoint'):
            cfg[key]=getattr(cli,key)
        out=cli.resume.resolve().parent
        if cli.run_dir and Path(cli.run_dir).resolve()!=out:
            raise ValueError('Resume in the original checkpoint directory; --run-dir must match')
        if not (out/'best.pt').is_file():raise FileNotFoundError('Resume requires sibling best.pt')
        print('Restoring model, losses, optimizer, scheduler and epoch plan from checkpoint.',flush=True)
    else:
        out=Path(cli.run_dir or f'runs/{cli.run_name}').resolve()
        if out.exists() and any(out.iterdir()):raise FileExistsError('Run directory exists; choose another or --resume last.pt')
    if checkpoint and checkpoint.get('representation')!='joint85_v1':
        raise ValueError('Use a joint85 checkpoint; original-head checkpoints are incompatible')
    cfg['representation']='joint85_v1'
    cfg['run_dir']=str(out);cfg['data']=str(Path(cfg['data']).resolve());cfg.pop('resume',None)
    for key in ('epochs','batch_size','threads','base_channels','blocks_per_stage','accumulation_steps','log_every'):
        if cfg[key]<1:raise ValueError(f'{key} must be positive')
    for key in ('workers','max_train_batches','max_val_batches','patience','visualize_every'):
        if cfg[key]<0:raise ValueError(f'{key} must be nonnegative')
    if not 0<cfg['min_lr']<=cfg['lr'] or cfg['weight_decay']<0 or cfg['grad_clip']<=0:
        raise ValueError('Invalid optimizer settings')
    fingerprint,metadata=data_fingerprint(cfg['data'])
    if not metadata['counts']['train'] or not metadata['counts']['val']:
        raise ValueError('Training requires nonempty train AND val splits. Do not substitute test for val.')
    if checkpoint and checkpoint['data_fingerprint']!=fingerprint:
        raise ValueError('Prepared-data metadata/manifests differ from the checkpoint')
    torch.set_num_threads(cfg['threads']);seed_all(cfg['seed'])
    device=resolve_device(cfg['device'],cfg['precision'])
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    model_config={k:cfg[k] for k in ('base_channels','blocks_per_stage','dropout')}
    model=BrickUNet(**model_config).to(device)
    loss_config={k:cfg[k] for k in ('occupancy_weight','joint_weight','type_aux_weight',
                                   'occupancy_pos_weight')}
    criterion=WeightedVoxelLoss(**loss_config).to(device)
    optimizer=AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=CosineAnnealingLR(optimizer,T_max=cfg['epochs'],eta_min=cfg['min_lr'])
    scaler=torch.amp.GradScaler('cuda',enabled=(device.type=='cuda' and cfg['precision']=='fp16'))
    start_epoch=0;global_step=0;best=math.inf;best_epoch=-1;bad_epochs=0
    if checkpoint:
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler']);scaler.load_state_dict(checkpoint['scaler'])
        start_epoch=checkpoint['next_epoch'];global_step=checkpoint['global_step']
        best=checkpoint['best_val'];best_epoch=checkpoint['best_epoch'];bad_epochs=checkpoint['bad_epochs']
    out.mkdir(parents=True,exist_ok=True)
    if start_epoch>=cfg['epochs']:
        print('Training plan already complete; evaluate best.pt.');return
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    parameter_count=sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(device=str(device),parameters=parameter_count,model=model_config,
        losses=loss_config,grid=metadata['grid'],counts=metadata['counts']),indent=2),flush=True)
    logger=ExperimentLogger({**cfg,'parameters':parameter_count,'data_fingerprint':fingerprint},out,
                            resume_id=checkpoint.get('wandb_id') if checkpoint else None)
    try:
        val_loader=make_loader(cfg['data'],'val',cfg['batch_size'],cfg['workers'],cfg['seed'])
        for epoch in range(start_epoch,cfg['epochs']):
            # Epoch-local seeds make restarting at an epoch boundary reproducible
            # for a fixed hardware/software/worker configuration.
            seed_all(cfg['seed']+epoch)
            loader=make_loader(cfg['data'],'train',cfg['batch_size'],cfg['workers'],cfg['seed']+epoch,
                drop_probability=cfg['drop_probability'],add_probability=cfg['add_probability'])
            batches=min(len(loader),cfg['max_train_batches']) if cfg['max_train_batches'] else len(loader)
            epoch_samples=min(len(loader.dataset),batches*cfg['batch_size'])
            model.train();optimizer.zero_grad(set_to_none=True)
            sums={};count=0;meter=VoxelMetrics();started=time.monotonic()
            epoch_lr=optimizer.param_groups[0]['lr']
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            for i,batch in enumerate(loader):
                if i>=batches:break
                batch=move_batch(batch,device);n=batch['input'].shape[0]
                with autocast(device,cfg['precision']):pred=model(batch['input'])
                losses=criterion(pred,batch)
                if not torch.isfinite(losses['total']):raise FloatingPointError('Nonfinite training loss')
                # Weight the final partial accumulation group by its actual sample
                # count, rather than shrinking its gradient or overcounting a short batch.
                group_start=(i//cfg['accumulation_steps'])*cfg['accumulation_steps']
                group_samples=min(cfg['accumulation_steps']*cfg['batch_size'],
                                  epoch_samples-group_start*cfg['batch_size'])
                scaler.scale(losses['total']*(n/group_samples)).backward()
                count+=n
                for key,v in losses.items():sums[key]=sums.get(key,0.)+float(v.detach())*n
                meter.update(pred,batch)
                end_group=(i+1)%cfg['accumulation_steps']==0 or i+1==batches
                if end_group:
                    scaler.unscale_(optimizer)
                    grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],
                                                              error_if_nonfinite=not scaler.is_enabled())
                    old_scale=scaler.get_scale()
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale()<old_scale:
                        print('FP16 overflow: optimizer update skipped and scale reduced.',flush=True)
                        continue
                    global_step+=1
                    if global_step%cfg['log_every']==0 or i+1==batches:
                        values={f'train_step/loss_{k}':float(v.detach()) for k,v in losses.items()}
                        values.update(optimizer_step=global_step,epoch=epoch+1,
                                      **{'train_step/lr':epoch_lr,'train_step/grad_norm':float(grad_norm)})
                        logger.log(values)
                        print(f'Epoch {epoch+1}/{cfg["epochs"]} batch {i+1}/{batches} '
                              f'loss={float(losses["total"].detach()):.4f}',flush=True)
            train={f'loss_{k}':v/count for k,v in sums.items()};train.update(meter.compute())
            train['seconds']=time.monotonic()-started;train['lr']=epoch_lr
            train['samples_per_second']=count/train['seconds']
            if device.type=='cuda':train['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated(device)/2**30
            for k,w in criterion.weights.items():train[f'weighted_loss_{k}']=train[f'loss_{k}']*w
            val,_,first=evaluate_loader(model,val_loader,criterion,device,cfg['precision'],
                                       max_batches=cfg['max_val_batches'])
            improved=val['loss_total']<best
            if improved:best=val['loss_total'];best_epoch=epoch+1;bad_epochs=0
            else:bad_epochs+=1
            scheduler.step()
            state=dict(representation='joint85_v1',format_version=1,config=cfg,model_config=model_config,loss_config=loss_config,
                model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),next_epoch=epoch+1,global_step=global_step,best_val=best,
                best_epoch=best_epoch,bad_epochs=bad_epochs,data_fingerprint=fingerprint,
                wandb_id=logger.id,torch_version=str(torch.__version__))
            if improved:save_checkpoint(out/'best.pt',state)
            save_checkpoint(out/'last.pt',state)
            record={'epoch':epoch+1,'optimizer_step':global_step,
                    **{f'train/{k}':v for k,v in train.items()},**{f'val/{k}':v for k,v in val.items()}}
            append_json(out/'metrics.jsonl',record);logger.log(record)
            logger.summary({'best_val_loss':best,'best_epoch':best_epoch})
            print(f'Epoch {epoch+1}: val loss={val["loss_total"]:.4f}, '
                  f'type acc={val["type_accuracy_fg"]:.3f}, XY anchor MAE={val["anchor_mae_xy_fg"]:.3f}',flush=True)
            if cfg['visualize_every'] and (epoch==0 or (epoch+1)%cfg['visualize_every']==0):
                paths=export_predictions(*first,out/'predictions',f'val_epoch_{epoch+1:04d}')
                logger.images(paths,epoch+1)
            if cfg['patience'] and bad_epochs>=cfg['patience']:
                print('Validation early stopping.',flush=True);break
        if cfg['log_checkpoint']:logger.checkpoint_artifact(out/'best.pt')
    except BaseException:
        logger.finish(exit_code=1);raise
    else:logger.finish()


if __name__=='__main__':main()

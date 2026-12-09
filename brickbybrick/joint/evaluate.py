"""Evaluate a saved checkpoint on val/test; export raw dense predictions."""
import argparse
import json
from pathlib import Path
import torch
from brickbybrick.joint.dataset import make_loader
from brickbybrick.joint.losses import JointVoxelLoss as WeightedVoxelLoss
from brickbybrick.joint.model import JointBrickUNet as BrickUNet
from brickbybrick.joint.plots import export_predictions
from brickbybrick.joint.runtime import ExperimentLogger,data_fingerprint,evaluate_loader,resolve_device,seed_all


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',default='/opt/dlami/nvme/brick-by-brick/prepared')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--precision',choices=['bf16','fp16','fp32'],default='bf16')
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--max-batches',type=int,default=0,help='Smoke tests only')
    p.add_argument('--save-samples',type=int,default=3)
    p.add_argument('--wandb-mode',choices=['online','offline','disabled'],default='online')
    a=p.parse_args()
    if min(a.batch_size,a.threads)<1 or min(a.workers,a.max_batches,a.save_samples)<0:
        p.error('Invalid counts')
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('Choose a fresh evaluation directory')
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if cp.get('representation')!='joint85_v1':raise ValueError('Expected joint85 checkpoint')
    fingerprint,meta=data_fingerprint(a.data)
    if cp['data_fingerprint']!=fingerprint:raise ValueError('Dataset fingerprint differs from checkpoint')
    torch.set_num_threads(a.threads);seed_all(cp['config']['seed'])
    device=resolve_device(a.device,a.precision)
    model=BrickUNet(**cp['model_config']).to(device);model.load_state_dict(cp['model'])
    criterion=WeightedVoxelLoss(**cp['loss_config']).to(device)
    loader=make_loader(a.data,a.split,a.batch_size,a.workers,cp['config']['seed'])
    a.out.mkdir(parents=True,exist_ok=True)
    cfg={**cp['config'],'wandb_mode':a.wandb_mode,'evaluation_split':a.split,
         'checkpoint':str(a.checkpoint.resolve()),'threshold':a.threshold,
         'training_wandb_id':cp.get('wandb_id'),'max_batches':a.max_batches}
    logger=ExperimentLogger(cfg,a.out,job_type=f'eval-{a.split}')
    try:
        result,meter,first=evaluate_loader(model,loader,criterion,device,a.precision,a.threshold,a.max_batches)
        result.update(split=a.split,checkpoint=str(a.checkpoint.resolve()),
            checkpoint_epoch=cp['next_epoch'],best_epoch=cp['best_epoch'],
            partial_evaluation=bool(a.max_batches and a.max_batches<len(loader)),
            training_was_limited=bool(cp['config']['max_train_batches'] or cp['config']['max_val_batches']),
            occupancy_threshold=a.threshold,data_fingerprint=fingerprint,
            per_type=meter.per_type(),type_confusion_matrix=meter.confusion.tolist())
        (a.out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        numeric={f'{a.split}/{k}':v for k,v in result.items() if isinstance(v,(int,float))}
        logger.log(numeric);logger.summary(numeric)
        paths=export_predictions(*first,a.out/'predictions','sample',
                                 limit=a.save_samples,threshold=a.threshold) if a.save_samples else []
        logger.images(paths,cp['next_epoch'])
        print(json.dumps(result,indent=2))
    except BaseException:
        logger.finish(exit_code=1);raise
    else:logger.finish()


if __name__=='__main__':main()

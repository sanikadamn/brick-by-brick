import contextlib
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from brickbybrick.common.metrics import VoxelMetrics


def seed_all(seed):
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def resolve_device(name,precision):
    device=torch.device('cuda' if name=='auto' and torch.cuda.is_available() else
                        'cpu' if name=='auto' else name)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: activate your GPU PyTorch environment or use --device cpu')
    if device.type=='cuda' and precision=='bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable; use --precision fp16 or fp32')
    return device


def autocast(device,precision):
    if device.type!='cuda' or precision=='fp32':return contextlib.nullcontext()
    return torch.autocast('cuda',dtype=torch.bfloat16 if precision=='bf16' else torch.float16)


def move_batch(batch,device):
    return {k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v
            for k,v in batch.items()}


def data_fingerprint(root):
    """Check the schema and split membership; hash manifests, not all NPZ bytes."""
    root=Path(root)
    from brickbybrick.core import FOOTPRINTS
    meta=json.loads((root/'metadata.json').read_text())
    if meta['layout_policy']!='canonical':
        raise ValueError('This deterministic trainer requires canonical layouts. Reprepare with --layout-policy canonical.')
    if [(t['size_x'],t['size_y']) for t in meta['types']]!=list(FOOTPRINTS):
        raise ValueError('Unexpected brick vocabulary')
    digest=hashlib.sha256((root/'metadata.json').read_bytes())
    objects,shapes={},{}
    for split in ('train','val','test'):
        data=(root/f'{split}.jsonl').read_bytes();digest.update(split.encode()+data)
        rows=[json.loads(line) for line in data.splitlines() if line]
        if len(rows)!=meta['counts'][split]:raise ValueError(f'Wrong {split} count')
        local_shapes=set()
        for r in rows:
            for lookup,key in ((objects,r['object_id']),(shapes,r['geometry_hash'])):
                if key in lookup and lookup[key]!=split:raise ValueError('Split leakage detected')
                lookup[key]=split
            if r['geometry_hash'] in local_shapes:raise ValueError('Duplicate inputs in canonical split')
            local_shapes.add(r['geometry_hash'])
    return digest.hexdigest(),meta


def save_checkpoint(path,state):
    path=Path(path);tmp=path.with_suffix('.pt.tmp')
    torch.save(state,tmp);tmp.replace(path)


def append_json(path,record):
    with Path(path).open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')


class ExperimentLogger:
    def __init__(self,config,out,job_type='train',resume_id=None):
        self.run=None;self.wandb=None
        if config['wandb_mode']=='disabled':return
        import wandb
        self.wandb=wandb
        kwargs=dict(project=config['wandb_project'],entity=config.get('wandb_entity') or None,
                    name=config['run_name']+(f'-{job_type}' if job_type!='train' else ''),
                    group=config['run_name'],job_type=job_type,config=config,
                    mode=config['wandb_mode'],dir=str(out))
        if resume_id and config['wandb_mode']=='online':kwargs.update(id=resume_id,resume='allow')
        # Offline resumes create separate local segments; they are not merged automatically.
        self.run=wandb.init(**kwargs)
        self.run.define_metric('epoch')
        self.run.define_metric('optimizer_step')
        self.run.define_metric('train_step/*',step_metric='optimizer_step')
        self.run.define_metric('train/*',step_metric='epoch')
        self.run.define_metric('val/*',step_metric='epoch')

    @property
    def id(self):return self.run.id if self.run else None
    def log(self,values):
        if self.run:self.run.log(values)
    def images(self,paths,epoch):
        if self.run and paths:
            self.run.log({'epoch':epoch,'predictions':[self.wandb.Image(str(p)) for p in paths]})
    def summary(self,values):
        if self.run:self.run.summary.update(values)
    def checkpoint_artifact(self,path):
        if self.run:
            artifact=self.wandb.Artifact(f'brick-unet-{self.run.id}',type='model')
            artifact.add_file(str(path));self.run.log_artifact(artifact,aliases=['best'])
    def finish(self,exit_code=0):
        if self.run:self.run.finish(exit_code=exit_code)


@torch.no_grad()
def evaluate_loader(model,loader,criterion,device,precision='fp32',threshold=.5,max_batches=0):
    model.eval();meter=VoxelMetrics(threshold);sums={};count=0;first=None
    start=time.monotonic()
    for i,batch in enumerate(loader):
        if max_batches and i>=max_batches:break
        batch=move_batch(batch,device)
        with autocast(device,precision):pred=model(batch['input'])
        losses=criterion(pred,batch)
        n=batch['input'].shape[0];count+=n
        for key,v in losses.items():
            if not torch.isfinite(v):raise FloatingPointError(f'Nonfinite evaluation loss: {key}')
            sums[key]=sums.get(key,0.)+float(v)*n
        meter.update(pred,batch)
        if first is None:
            first=({k:v.detach().cpu() for k,v in pred.items()},
                   {k:v.detach().cpu() if isinstance(v,torch.Tensor) else v for k,v in batch.items()})
    if not count:raise ValueError('Empty evaluation loader')
    result={f'loss_{k}':v/count for k,v in sums.items()}
    result.update(meter.compute());result['seconds']=time.monotonic()-start
    for k,w in criterion.weights.items():result[f'weighted_loss_{k}']=result[f'loss_{k}']*w
    return result,meter,first

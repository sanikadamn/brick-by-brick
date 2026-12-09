"""Joint runtime reuses baseline utilities; checkpoint data hashes include vocabulary."""
import hashlib
import time
import torch
from brickbybrick.joint.metrics import JointMetrics as VoxelMetrics
from brickbybrick.joint.encoding import TABLE,VERSION
from brickbybrick.common.training_utils import (ExperimentLogger,append_json,autocast,move_batch,
    resolve_device,save_checkpoint,seed_all,data_fingerprint as original_fingerprint)

def data_fingerprint(root):
    digest,meta=original_fingerprint(root)
    return hashlib.sha256((digest+VERSION+str(TABLE.tolist())).encode()).hexdigest(),meta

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

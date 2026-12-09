"""One forward/backward step: demonstrates loader/loss compatibility, not training."""
import argparse
import torch
from torch import nn
from brickbybrick.common.dataset import make_loader,dense_losses


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/prepared')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--drop-probability',type=float,default=0.)
    a=p.parse_args()
    torch.manual_seed(42)
    loader=make_loader(a.data,batch_size=a.batch_size,num_workers=a.workers,
                       drop_probability=a.drop_probability)
    batch=next(iter(loader))
    for key,value in batch.items():
        print(key,tuple(value.shape) if isinstance(value,torch.Tensor) else value,
              value.dtype if isinstance(value,torch.Tensor) else '')
    # Replace this small smoke-test network with your 3D U-Net backbone.
    model=nn.Sequential(nn.Conv3d(1,16,3,padding=1),nn.ReLU(),
                        nn.Conv3d(16,18,1))  # 1 occupancy + 14 types + 3 offsets
    output=model(batch['input'])
    losses=dense_losses({'occupancy':output[:,:1], 'brick_type':output[:,1:15],
                         'anchor_offset':output[:,15:]},batch)
    losses['total'].backward()
    print('Losses:',{k:float(v.detach()) for k,v in losses.items()})
    print('Forward/backward step complete; no model was trained or saved.')


if __name__=='__main__':
    main()

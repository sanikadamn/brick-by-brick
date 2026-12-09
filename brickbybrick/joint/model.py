"""Same residual U-Net backbone, separate occupancy and 85-way joint heads."""
import torch
from torch import nn
import torch.nn.functional as F
from brickbybrick.common.backbone import BrickUNet,norm
from brickbybrick.joint.encoding import TABLE

class JointBrickUNet(BrickUNet):
    def __init__(self,base_channels=32,blocks_per_stage=2,dropout=.1):
        super().__init__(base_channels,blocks_per_stage,dropout)
        # Remove the independent type and anchor heads from THIS subclass only.
        del self.type_head;del self.anchor_head
        c=base_channels
        self.joint_head=nn.Sequential(nn.Conv3d(c,c,3,padding=1,bias=False),norm(c),
                                     nn.SiLU(),nn.Conv3d(c,85,1))
        self.register_buffer('joint_table',torch.from_numpy(TABLE.copy()))
    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or min(x.shape[-3:])<8:
            raise ValueError('Expected [B,1,Z,Y,X], spatial dimensions >=8')
        skips=[]
        for i,encoder in enumerate(self.encoders):
            x=encoder(self.pool(x) if i else x);skips.append(x)
        for decoder,skip in zip(self.decoders,reversed(skips[:-1])):
            x=F.interpolate(x,size=skip.shape[-3:],mode='trilinear',align_corners=False)
            x=decoder(torch.cat([x,skip],1))
        logits=self.joint_head(x)
        # Hard MAP joint decoding for metrics/plots, not used in differentiable loss.
        values=self.joint_table[logits.argmax(1)]
        types=F.one_hot(values[...,0],14).movedim(-1,1).float()
        offsets=torch.stack([-values[...,1],-values[...,2],torch.zeros_like(values[...,1])],1).float()
        return dict(occupancy=self.occupancy_head(x),joint_logits=logits,
                    brick_type=types,anchor_offset=offsets)

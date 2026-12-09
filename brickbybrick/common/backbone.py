"""Residual 3D U-Net: occupancy, 14 oriented types, and XYZ anchor offsets."""
import torch
from torch import nn
import torch.nn.functional as F


def norm(channels):
    groups=next(g for g in (8,4,2,1) if channels%g==0)
    return nn.GroupNorm(groups,channels)


class ResidualBlock(nn.Module):
    def __init__(self,cin,cout,dropout=0.):
        super().__init__()
        self.body=nn.Sequential(nn.Conv3d(cin,cout,3,padding=1,bias=False),norm(cout),
            nn.SiLU(),nn.Dropout3d(dropout),
            nn.Conv3d(cout,cout,3,padding=1,bias=False),norm(cout))
        self.skip=nn.Conv3d(cin,cout,1,bias=False) if cin!=cout else nn.Identity()
    def forward(self,x):
        return F.silu(self.body(x)+self.skip(x))


def stage(cin,cout,blocks,dropout):
    return nn.Sequential(ResidualBlock(cin,cout,dropout),
                         *(ResidualBlock(cout,cout,dropout) for _ in range(blocks-1)))


class BrickUNet(nn.Module):
    def __init__(self,base_channels=48,blocks_per_stage=2,dropout=.1,num_types=14):
        super().__init__()
        if base_channels<4 or blocks_per_stage<1 or not 0<=dropout<1:
            raise ValueError('Invalid model configuration')
        c=[base_channels*2**i for i in range(4)]
        self.encoders=nn.ModuleList([stage(1,c[0],blocks_per_stage,dropout)]+
            [stage(c[i-1],c[i],blocks_per_stage,dropout) for i in range(1,4)])
        self.pool=nn.MaxPool3d(2,ceil_mode=True)
        self.decoders=nn.ModuleList([
            stage(c[i+1]+c[i],c[i],blocks_per_stage,dropout) for i in (2,1,0)])
        def head(n):
            return nn.Sequential(nn.Conv3d(c[0],c[0],3,padding=1,bias=False),
                                 norm(c[0]),nn.SiLU(),nn.Conv3d(c[0],n,1))
        self.occupancy_head=head(1)
        self.type_head=head(num_types)
        self.anchor_head=head(3)
        # Start by voting for the voxel itself. The head learns local offsets.
        nn.init.zeros_(self.anchor_head[-1].weight)
        nn.init.zeros_(self.anchor_head[-1].bias)

    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or min(x.shape[-3:])<8:
            raise ValueError('Expected [B,1,Z,Y,X], spatial dimensions >=8')
        skips=[]
        for i,encoder in enumerate(self.encoders):
            x=encoder(self.pool(x) if i else x)
            skips.append(x)
        for decoder,skip in zip(self.decoders,reversed(skips[:-1])):
            x=F.interpolate(x,size=skip.shape[-3:],mode='trilinear',align_corners=False)
            x=decoder(torch.cat([x,skip],dim=1))
        return {'occupancy':self.occupancy_head(x),'brick_type':self.type_head(x),
                'anchor_offset':self.anchor_head(x)}

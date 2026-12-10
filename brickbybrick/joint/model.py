"""Same residual U-Net backbone, separate occupancy and 85-way joint heads."""
import torch
from torch import nn
import torch.nn.functional as F
from brickbybrick.common.backbone import BrickUNet,norm
from brickbybrick.joint.encoding import TABLE

class SpatialAttentionGate(nn.Module):
    """Additive attention gate on one skip connection: the upsampled decoder feature
    scores every encoder voxel and reweights the skipped features before concatenation."""
    def __init__(self, skip_channels, decoder_channels):
        super().__init__()
        hidden = skip_channels // 2
        self.skip_projection = nn.Conv3d(skip_channels, hidden, 1, bias=False)
        self.decoder_projection = nn.Conv3d(decoder_channels, hidden, 1, bias=False)
        self.score = nn.Conv3d(hidden, 1, 1)

    def forward(self, skip, decoder):
        features = self.skip_projection(skip) + self.decoder_projection(decoder)
        return skip * self.score(F.silu(features)).sigmoid()


class JointBrickUNet(BrickUNet):
    def __init__(self,base_channels=32,blocks_per_stage=2,dropout=.1,
                 attention=False, high_resolution_blocks=None):
        super().__init__(base_channels,blocks_per_stage,dropout)
        if high_resolution_blocks is not None:
            if not 1 <= high_resolution_blocks <= blocks_per_stage:
                raise ValueError('High-resolution blocks must be between 1 and blocks_per_stage')
            self.encoders[0] = self.encoders[0][:high_resolution_blocks]
            self.decoders[-1] = self.decoders[-1][:high_resolution_blocks]
        # Remove the independent type and anchor heads from THIS subclass only.
        del self.type_head;del self.anchor_head
        c=base_channels
        self.joint_head=nn.Sequential(nn.Conv3d(c,c,3,padding=1,bias=False),norm(c),
                                     nn.SiLU(),nn.Conv3d(c,85,1))
        self.attention_gates = nn.ModuleList(
            SpatialAttentionGate(c * 2**level, c * 2**(level + 1))
            for level in (2, 1, 0)
        ) if attention else None
        self.register_buffer('joint_table',torch.from_numpy(TABLE.copy()))
    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or min(x.shape[-3:])<8:
            raise ValueError('Expected [B,1,Z,Y,X], spatial dimensions >=8')
        skips=[]
        for i,encoder in enumerate(self.encoders):
            x=encoder(self.pool(x) if i else x);skips.append(x)
        for level, (decoder, skip) in enumerate(zip(self.decoders, reversed(skips[:-1]))):
            x=F.interpolate(x,size=skip.shape[-3:],mode='trilinear',align_corners=False)
            if self.attention_gates is not None:
                skip = self.attention_gates[level](skip, x)
            x=decoder(torch.cat([x,skip],1))
        logits=self.joint_head(x)
        # Hard MAP joint decoding for metrics/plots, not used in differentiable loss.
        values=self.joint_table[logits.argmax(1)]
        types=F.one_hot(values[...,0],14).movedim(-1,1).float()
        offsets=torch.stack([-values[...,1],-values[...,2],torch.zeros_like(values[...,1])],1).float()
        return dict(occupancy=self.occupancy_head(x),joint_logits=logits,
                    brick_type=types,anchor_offset=offsets)

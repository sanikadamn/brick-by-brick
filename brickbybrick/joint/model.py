"""Same residual U-Net backbone, separate occupancy and 85-way joint heads."""
import torch
from torch import nn
import torch.nn.functional as F
from brickbybrick.common.backbone import BrickUNet,norm
from brickbybrick.joint.encoding import TABLE


class AttentionGate(nn.Module):
    """Additive attention gate (Attention U-Net) over one skip connection.

    The upsampled decoder feature g gates the encoder skip x: both are projected
    to `inter` channels with 1x1x1 convolutions, summed, rectified, scored to a
    single channel and squashed to per-voxel coefficients in (0,1) that reweight
    the skip before it is concatenated into the decoder.
    """
    def __init__(self,decoder_channels,skip_channels,inter):
        super().__init__()
        self.decoder_projection=nn.Conv3d(decoder_channels,inter,1,bias=False)
        self.skip_projection=nn.Conv3d(skip_channels,inter,1,bias=False)
        self.score=nn.Conv3d(inter,1,1)
    def forward(self,g,skip):
        a=F.silu(self.decoder_projection(g)+self.skip_projection(skip))
        return skip*torch.sigmoid(self.score(a))


class JointBrickUNet(BrickUNet):
    def __init__(self,base_channels=32,blocks_per_stage=2,dropout=.1,
                 attention=False,high_resolution_blocks=None,**_ignored):
        super().__init__(base_channels,blocks_per_stage,dropout)
        # Remove the independent type and anchor heads from THIS subclass only.
        del self.type_head;del self.anchor_head
        c=base_channels
        self.joint_head=nn.Sequential(nn.Conv3d(c,c,3,padding=1,bias=False),norm(c),
                                     nn.SiLU(),nn.Conv3d(c,85,1))
        self.register_buffer('joint_table',torch.from_numpy(TABLE.copy()))
        self.attention=bool(attention)
        if self.attention:
            ch=[base_channels*2**i for i in range(4)]   # encoder/skip channel widths
            # Decoder steps k=0,1,2 upsample feature ch[3-k] and gate skip ch[2-k].
            self.attention_gates=nn.ModuleList(
                [AttentionGate(ch[3-k],ch[2-k],ch[2-k]//2) for k in range(3)])
    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=1 or min(x.shape[-3:])<8:
            raise ValueError('Expected [B,1,Z,Y,X], spatial dimensions >=8')
        skips=[]
        for i,encoder in enumerate(self.encoders):
            x=encoder(self.pool(x) if i else x);skips.append(x)
        gates=self.attention_gates if getattr(self,'attention',False) else [None]*len(self.decoders)
        for decoder,gate,skip in zip(self.decoders,gates,reversed(skips[:-1])):
            x=F.interpolate(x,size=skip.shape[-3:],mode='trilinear',align_corners=False)
            if gate is not None: skip=gate(x,skip)
            x=decoder(torch.cat([x,skip],1))
        logits=self.joint_head(x)
        # Hard MAP joint decoding for metrics/plots, not used in differentiable loss.
        values=self.joint_table[logits.argmax(1)]
        types=F.one_hot(values[...,0],14).movedim(-1,1).float()
        offsets=torch.stack([-values[...,1],-values[...,2],torch.zeros_like(values[...,1])],1).float()
        return dict(occupancy=self.occupancy_head(x),joint_logits=logits,
                    brick_type=types,anchor_offset=offsets)

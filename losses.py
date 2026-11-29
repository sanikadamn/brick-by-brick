"""Exactly three task losses with independent scalar coefficients."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class WeightedVoxelLoss(nn.Module):
    def __init__(self,occupancy_weight=1.,type_weight=1.,anchor_weight=1.,
                 occupancy_pos_weight=1.,anchor_beta=1.):
        super().__init__()
        self.weights={'occupancy':occupancy_weight,'brick_type':type_weight,
                      'anchor_offset':anchor_weight}
        if any(not math.isfinite(w) or w<0 for w in self.weights.values()) or sum(self.weights.values())<=0:
            raise ValueError('Loss weights must be finite/nonnegative, with at least one positive')
        if not math.isfinite(occupancy_pos_weight) or occupancy_pos_weight<=0:
            raise ValueError('Occupancy positive weight must be finite and positive')
        if not math.isfinite(anchor_beta) or anchor_beta<=0:
            raise ValueError('Anchor beta must be finite and positive')
        self.register_buffer('pos_weight',torch.tensor(float(occupancy_pos_weight)))
        self.beta=anchor_beta

    def forward(self,pred,batch):
        # Float32 arithmetic protects large masked sums when model uses fp16/bf16.
        # Compute a per-object loss, then average objects equally within a batch.
        mask=batch['valid_mask'].float()
        count=mask.flatten(1).sum(1).clamp_min(1)
        occ=F.binary_cross_entropy_with_logits(
            pred['occupancy'].float()[:,:,:20,:20,:20],
            batch['occupancy'].float()[:,:,:20,:20,:20],
            pos_weight=self.pos_weight,reduction='none').flatten(1).mean(1)
        typ=F.cross_entropy(pred['brick_type'].float(),batch['brick_type'],
                            ignore_index=-100,reduction='none')
        typ=(typ*mask).flatten(1).sum(1)/count
        anc=F.smooth_l1_loss(pred['anchor_offset'].float(),batch['anchor_offset'].float(),
                             beta=self.beta,reduction='none')
        anc=(anc*mask[:,None]).flatten(1).sum(1)/(3*count)
        parts={'occupancy':occ.mean(),'brick_type':typ.mean(),'anchor_offset':anc.mean()}
        parts['total']=sum(self.weights[k]*v for k,v in parts.items())
        return parts

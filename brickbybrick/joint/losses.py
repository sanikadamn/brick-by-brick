"""Joint CE replaces anchor regression. Optional type-marginal CE is auxiliary."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from brickbybrick.joint.encoding import START

class JointVoxelLoss(nn.Module):
    def __init__(self,occupancy_weight=.1,joint_weight=1.,type_aux_weight=0.,occupancy_pos_weight=1.):
        super().__init__()
        self.weights=dict(occupancy=occupancy_weight,joint=joint_weight,type_aux=type_aux_weight)
        if any(not math.isfinite(w) or w<0 for w in self.weights.values()) or sum(self.weights.values())<=0:
            raise ValueError('Finite nonnegative weights required, at least one positive')
        if not math.isfinite(occupancy_pos_weight) or occupancy_pos_weight<=0:raise ValueError('Bad BCE positive weight')
        self.register_buffer('pos_weight',torch.tensor(float(occupancy_pos_weight)))
    def forward(self,pred,batch):
        occ=F.binary_cross_entropy_with_logits(pred['occupancy'].float()[:,:,:20,:20,:20],
            batch['occupancy'].float()[:,:,:20,:20,:20],pos_weight=self.pos_weight)
        mask=batch['valid_mask'].float();count=mask.flatten(1).sum(1).clamp_min(1)
        def mean_fg(x):return ((x*mask).flatten(1).sum(1)/count).mean()
        logits=pred['joint_logits'].float()
        joint=mean_fg(F.cross_entropy(logits,batch['joint_class'],ignore_index=-100,reduction='none'))
        # logsumexp over positions gives the categorical marginal over brick types.
        marginal=torch.stack([torch.logsumexp(logits[:,int(START[t]):int(START[t+1])],1)
                              for t in range(14)],1)
        typ=mean_fg(F.cross_entropy(marginal,batch['brick_type'],ignore_index=-100,reduction='none'))
        parts=dict(occupancy=occ,joint=joint,type_aux=typ)
        parts['total']=sum(self.weights[k]*v for k,v in parts.items())
        return parts

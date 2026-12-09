import torch
from brickbybrick.common.metrics import VoxelMetrics
class JointMetrics(VoxelMetrics):
    def __init__(self,threshold=.5):
        super().__init__(threshold);self.joint_labels_correct=0;self.joint_labels_count=0
    @torch.no_grad()
    def update(self,pred,batch):
        super().update(pred,batch)
        mask=batch['valid_mask'][:,:20,:20,:20]
        labels=pred['joint_logits'][:,:,:20,:20,:20].argmax(1)
        self.joint_labels_correct+=int(((labels==batch['joint_class'][:,:20,:20,:20])&mask).sum())
        self.joint_labels_count+=int(mask.sum())
    def compute(self):
        return {**super().compute(),'joint_class_accuracy_fg':self.joint_labels_correct/max(1,self.joint_labels_count)}

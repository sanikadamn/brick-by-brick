"""Native-grid voxel metrics; no claim of physical assembly validity."""
import numpy as np
import torch


class VoxelMetrics:
    def __init__(self,threshold=.5):
        if not 0<threshold<1:
            raise ValueError('Occupancy threshold must lie in (0,1)')
        self.threshold=threshold
        self.tp=self.fp=self.fn=self.fg=self.type_correct=self.anchor_correct=0
        self.joint_correct=self.exact=self.samples=0
        self.anchor_abs=self.anchor_xy_abs=0.
        self.confusion=np.zeros((14,14),dtype=np.int64)

    @torch.no_grad()
    def update(self,pred,batch):
        crop=(slice(None),slice(None),slice(0,20),slice(0,20),slice(0,20))
        p=(pred['occupancy'][crop].float().sigmoid()[:,0]>=self.threshold)
        y=batch['occupancy'][crop][:,0].bool()
        pt=pred['brick_type'][crop].argmax(1)
        yt=batch['brick_type'][:,:20,:20,:20]
        delta=(pred['anchor_offset'][crop].float()-batch['anchor_offset'][crop]).abs()
        anchor_ok=(pred['anchor_offset'][crop].float().round()==
                   batch['anchor_offset'][crop]).all(1)
        type_ok=pt==yt
        self.tp+=int((p&y).sum());self.fp+=int((p&~y).sum());self.fn+=int((~p&y).sum())
        self.fg+=int(y.sum());self.type_correct+=int((type_ok&y).sum())
        self.anchor_correct+=int((anchor_ok&y).sum())
        self.anchor_abs+=float((delta*y[:,None]).sum())
        self.anchor_xy_abs+=float((delta[:,:2]*y[:,None]).sum())
        self.joint_correct+=int((p&type_ok&anchor_ok&y).sum())
        exact_occ=(p==y).flatten(1).all(1)
        exact_labels=((type_ok&anchor_ok)|~y).flatten(1).all(1)
        self.exact+=int((exact_occ&exact_labels).sum());self.samples+=y.shape[0]
        ids=14*yt[y]+pt[y]
        self.confusion+=torch.bincount(ids,minlength=196).reshape(14,14).cpu().numpy()

    def compute(self):
        def div(a,b,empty=0.):return a/b if b else empty
        return dict(occupancy_iou=div(self.tp,self.tp+self.fp+self.fn,1.),
            occupancy_precision=div(self.tp,self.tp+self.fp),
            occupancy_recall=div(self.tp,self.tp+self.fn),
            occupancy_f1=div(2*self.tp,2*self.tp+self.fp+self.fn,1.),
            type_accuracy_fg=div(self.type_correct,self.fg),
            anchor_mae_xyz_fg=div(self.anchor_abs,3*self.fg),
            anchor_mae_xy_fg=div(self.anchor_xy_abs,2*self.fg),
            anchor_rounded_accuracy_fg=div(self.anchor_correct,self.fg),
            joint_accuracy_fg=div(self.joint_correct,self.fg),
            exact_reference_fraction=div(self.exact,self.samples),samples=self.samples)

    def per_type(self):
        from brickbybrick.core import FOOTPRINTS
        return [dict(id=i,footprint=f'{sx}x{sy}',support=int(self.confusion[i].sum()),
                     accuracy=float(self.confusion[i,i]/self.confusion[i].sum())
                     if self.confusion[i].sum() else None)
                for i,(sx,sy) in enumerate(FOOTPRINTS)]

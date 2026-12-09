"""Adapt original prepared data on demand; original archives are never modified."""
import torch
from torch.utils.data import DataLoader
from brickbybrick.common.dataset import BrickVoxelDataset
from brickbybrick.joint.encoding import encode_joint

class JointVoxelDataset(BrickVoxelDataset):
    def __getitem__(self,index):
        item=super().__getitem__(index)
        # Derive from clean TARGETS, even when input corruption is enabled.
        item['joint_class']=torch.from_numpy(encode_joint(item['brick_type'].numpy(),
            item['anchor_offset'].numpy(),item['valid_mask'].numpy()))
        return item

def make_loader(root,split='train',batch_size=8,num_workers=0,seed=42,**kwargs):
    ds=JointVoxelDataset(root,split,**kwargs)
    if not len(ds):raise ValueError(f'Empty {split} split')
    return DataLoader(ds,batch_size=batch_size,shuffle=split=='train',num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed),drop_last=False)

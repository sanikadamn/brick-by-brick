"""Lazy PyTorch loading: only the current batch of dense arrays enters RAM."""
import json
import warnings
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader
import numpy as np
from brickbybrick.core import FOOTPRINTS


class BrickVoxelDataset(Dataset):
    def __init__(self,root,split='train',drop_probability=0.,add_probability=0.):
        self.root=Path(root)
        self.metadata=json.loads((self.root/'metadata.json').read_text())
        if self.metadata['layout_policy']=='all':
            warnings.warn('All-layout mode can give identical inputs conflicting targets. '
                          'Use a structured multi-reference objective or canonical mode.',stacklevel=2)
        if [(t['size_x'],t['size_y']) for t in self.metadata['types']]!=list(FOOTPRINTS):
            raise ValueError('Incompatible type vocabulary')
        if split not in ('train','val','test'):
            raise ValueError('Unknown split')
        if not 0<=drop_probability<=1 or not 0<=add_probability<=1:
            raise ValueError('Corruption probabilities must lie in [0,1]')
        if split!='train' and (drop_probability or add_probability):
            raise ValueError('This loader only enables random corruption for training')
        self.rows=[json.loads(s) for s in (self.root/f'{split}.jsonl').read_text().splitlines() if s]
        self.drop_probability=drop_probability
        self.add_probability=add_probability

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        with np.load(self.root/row['file'],allow_pickle=False) as data:
            # Explicit copies ensure no dependency on the closed archive.
            item={k:torch.from_numpy(data[k].copy()) for k in
                  ['input','occupancy','brick_type','anchor_xyz','anchor_offset','valid_mask']}
        for key in ['input','occupancy','anchor_xyz','anchor_offset']:
            item[key]=item[key].float()
        item['brick_type']=item['brick_type'].long()
        item['valid_mask']=item['valid_mask'].bool()
        clean=item['input'].clone()
        if self.drop_probability:
            item['input'][(clean>0)&(torch.rand_like(clean)<self.drop_probability)]=0
        if self.add_probability:
            # Restrict noise to native grid; larger grids contain fixed padding.
            native=torch.zeros_like(clean,dtype=torch.bool)
            native[:,:20,:20,:20]=True
            item['input'][(clean==0)&native&(torch.rand_like(clean)<self.add_probability)]=1
        # Variable-length captions/brick lists stay in the manifest; default
        # collation works because all tensor shapes are fixed.
        item['structure_id']=row['structure_id']
        return item


def make_loader(root,split='train',batch_size=8,num_workers=0,seed=42,**kwargs):
    ds=BrickVoxelDataset(root,split,**kwargs)
    if not len(ds):
        raise ValueError(f'Empty {split} split; use more data or adjust validation fraction')
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(ds,batch_size=batch_size,shuffle=(split=='train'),
                      num_workers=num_workers,pin_memory=torch.cuda.is_available(),
                      generator=generator,drop_last=False)


def dense_losses(prediction,batch):
    """Expected head shapes: occupancy B,1,Z,Y,X; type B,14,Z,Y,X;
    anchor_offset B,3,Z,Y,X. Offsets are in stud/layer units, NOT normalized.
    Foreground is determined by the CLEAN TARGET, never by input corruption.
    """
    import torch.nn.functional as F
    occ=F.binary_cross_entropy_with_logits(prediction['occupancy'],batch['occupancy'])
    mask=batch['valid_mask']
    if mask.any():
        typ=F.cross_entropy(prediction['brick_type'],batch['brick_type'],ignore_index=-100)
        per_coordinate=F.smooth_l1_loss(prediction['anchor_offset'],
                                       batch['anchor_offset'],reduction='none')
        anchor=(per_coordinate*mask[:,None]).sum()/(3*mask.sum())
    else:
        # Remain finite and differentiable even for an empty synthetic batch.
        typ=prediction['brick_type'].sum()*0
        anchor=prediction['anchor_offset'].sum()*0
    return {'occupancy':occ,'brick_type':typ,'anchor_offset':anchor,
            'total':occ+typ+anchor}


def offsets_to_absolute(offsets):
    """Convert network output [B,3,Z,Y,X] to absolute XYZ anchor coordinates."""
    z,y,x=torch.meshgrid(*(torch.arange(n,device=offsets.device,dtype=offsets.dtype)
                           for n in offsets.shape[-3:]),indexing='ij')
    return offsets+torch.stack([x,y,z])[None]

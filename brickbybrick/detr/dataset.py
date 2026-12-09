"""On-demand set targets from original or joint85 prepared data. No conversion."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from brickbybrick.core import TYPE_TO_ID
from brickbybrick.common.brick_audit import voxel_grid
from brickbybrick.detr.geometry import target_from_arrays, transform_xy


class BrickSetDataset(Dataset):
    def __init__(self, root, split, num_queries, augment_xy=False, drop_probability=0., add_probability=0.):
        self.root = Path(root)
        self.rows = [json.loads(s) for s in (self.root / f'{split}.jsonl').read_text().splitlines() if s]
        self.num_queries = num_queries
        self.augment = augment_xy
        self.drop, self.add = drop_probability, add_probability
        if not len(self.rows):
            raise ValueError(f'Empty {split} split')
        if min(self.drop, self.add) < 0 or max(self.drop, self.add) > 1:
            raise ValueError('Noise probabilities must be in [0,1]')
        if split != 'train' and (augment_xy or self.drop or self.add):
            raise ValueError('Augmentation is allowed only for train')
        for row in self.rows:
            if row['brick_count'] > num_queries:
                raise ValueError(f"{split} sample {row['structure_id']} has {row['brick_count']} bricks > {num_queries} queries")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(self.root / row['file'], allow_pickle=False) as data:
            grid = voxel_grid(data['input'])[:20, :20, :20].astype(np.float32)
            occupancy = voxel_grid(data['occupancy'])[:20, :20, :20].astype(np.float32)
            bricks, types, xyz = target_from_arrays(data)
        if len(bricks) > self.num_queries or len(bricks) != row['brick_count']:
            raise ValueError('Brick count differs from manifest or exceeds query capacity')
        if self.augment:
            k, flip = int(torch.randint(4, ()).item()), bool(torch.randint(2, ()).item())
            grid, _ = transform_xy(grid, bricks, k, flip)
            occupancy, bricks = transform_xy(occupancy, bricks, k, flip)
            types = np.array([TYPE_TO_ID[tuple(b[:2])] for b in bricks], dtype=np.int64)
            xyz = bricks[:, 2:].copy()
        clean = grid.copy()
        if self.drop:
            grid[(clean > 0) & (torch.rand(grid.shape).numpy() < self.drop)] = 0
        if self.add:
            grid[(clean == 0) & (torch.rand(grid.shape).numpy() < self.add)] = 1
        return dict(input=torch.from_numpy(grid[None]), occupancy=torch.from_numpy(occupancy),
                    target=dict(types=torch.from_numpy(types), anchors=torch.from_numpy(xyz),
                                bricks=torch.from_numpy(bricks)), structure_id=row['structure_id'])


def collate_sets(items):
    return dict(input=torch.stack([i['input'] for i in items]),
                occupancy=torch.stack([i['occupancy'] for i in items]),
                targets=[i['target'] for i in items], structure_id=[i['structure_id'] for i in items])


def make_loader(root, split, num_queries, batch_size=4, workers=2, seed=42, **kwargs):
    ds = BrickSetDataset(root, split, num_queries, **kwargs)
    return DataLoader(ds, batch_size=batch_size, shuffle=split == 'train', num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(seed),
                      collate_fn=collate_sets, drop_last=False)


def choose_queries(root, requested=0):
    """Determine capacity from train+val manifests only; never silently truncate."""
    counts = []
    for split in ('train', 'val'):
        counts += [json.loads(s)['brick_count'] for s in (Path(root) / f'{split}.jsonl').read_text().splitlines() if s]
    maximum = max(counts, default=0)
    if requested and requested < maximum:
        raise ValueError(f'Need >= {maximum} queries to represent all train/val targets')
    return requested or max(32, ((maximum + 31) // 32) * 32)

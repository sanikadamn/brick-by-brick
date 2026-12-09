"""Write input/target PNGs, per-voxel CSVs, and a compact textual sample summary."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Rectangle
import numpy as np
from brickbybrick.core import FOOTPRINTS


def render(root,row,out):
    with np.load(root/row['file'],allow_pickle=False) as d:
        sample={k:d[k].copy() for k in d.files}
    occ=sample['input'][0].astype(bool)
    z=int(np.argmax(occ.sum(axis=(1,2))))
    grid=occ.shape[0]
    stem=Path(row['file']).stem
    fig=plt.figure(figsize=(16,5),layout='constrained')
    ax=fig.add_subplot(131,projection='3d')
    ax.voxels(occ.transpose(2,1,0),facecolors='#60a5fa',edgecolor='#1e3a5f',linewidth=.15)
    ax.set(xlabel='x',ylabel='y',zlabel='z (layers)',title='Input: occupancy only')
    ax.set_xlim(0,grid);ax.set_ylim(0,grid);ax.set_zlim(0,grid)
    ax.set_box_aspect((1,1,1))
    colors=plt.get_cmap('tab20')(np.linspace(0,1,len(FOOTPRINTS)))
    ax=fig.add_subplot(132)
    image=np.ma.masked_where(~occ[z],sample['brick_type'][z])
    cmap=ListedColormap(colors);cmap.set_bad('#f1f5f9')
    im=ax.imshow(image,origin='lower',cmap=cmap,
                 norm=BoundaryNorm(np.arange(-.5,len(FOOTPRINTS)+.5),len(FOOTPRINTS)))
    ax.set(title=f'Target: oriented brick type, layer z={z}',xlabel='x',ylabel='y')
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04,ticks=np.arange(len(FOOTPRINTS)))
    cb.ax.set_yticklabels([f'{i}: {sx}x{sy}' for i,(sx,sy) in enumerate(FOOTPRINTS)])
    ax=fig.add_subplot(133)
    ax.imshow(occ[z],origin='lower',cmap='Greys',vmin=0,vmax=3)
    for i,(sx,sy,x,y,bz) in enumerate(sample['bricks']):
        if bz!=z:
            continue
        color=colors[i%len(colors)]
        ax.add_patch(Rectangle((x-.5,y-.5),sx,sy,facecolor=color,alpha=.55,edgecolor='black'))
        ax.plot(x,y,'k*',ms=7)
        for vy in range(y,y+sy):
            for vx in range(x,x+sx):
                if vx!=x or vy!=y:
                    ax.annotate('',xy=(x,y),xytext=(vx,vy),
                                arrowprops=dict(arrowstyle='->',color='black',lw=.6,alpha=.65))
    ax.set(title='Target: brick partitions + anchor votes',xlabel='x',ylabel='y',
           xlim=(-.5,grid-.5),ylim=(-.5,grid-.5),aspect='equal')
    fig.suptitle(f"{row['structure_id']} | {row['brick_count']} bricks | {row['occupied_voxels']} occupied cells",fontsize=11)
    fig.savefig(out/f'{stem}.png',dpi=150)
    plt.close(fig)
    with (out/f'{stem}_voxels.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['x','y','z','input','occupancy','type_id','size_x','size_y',
                    'anchor_x','anchor_y','anchor_z','offset_x','offset_y','offset_z'])
        for zz,yy,xx in np.argwhere(occ):
            t=int(sample['brick_type'][zz,yy,xx])
            w.writerow([xx,yy,zz,1,1,t,*FOOTPRINTS[t],
                        *sample['anchor_xyz'][:,zz,yy,xx],
                        *sample['anchor_offset'][:,zz,yy,xx]])
    return dict(row,plotted_layer=z,preview=f'{stem}.png',
                first_bricks=sample['bricks'][:5].tolist(),
                tensor_shapes={k:list(v.shape) for k,v in sample.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/prepared'))
    p.add_argument('--out',type=Path,default=Path('previews'))
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--split',choices=['train','val','test','all'],default='all')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.count<1:
        p.error('--count must be positive')
    rows=[]
    for split in ('train','val','test') if a.split=='all' else (a.split,):
        rows.extend(json.loads(s) for s in (a.data/f'{split}.jsonl').read_text().splitlines() if s)
    a.out.mkdir(parents=True,exist_ok=True)
    indices=np.random.default_rng(a.seed).permutation(len(rows))[:a.count]
    summaries=[render(a.data,rows[i],a.out) for i in indices]
    (a.out/'summary.json').write_text(json.dumps(summaries,indent=2))
    print(f'Wrote {len(summaries)} PNG/CSV pairs to {a.out}')

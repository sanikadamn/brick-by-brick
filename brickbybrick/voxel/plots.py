"""Ground truth/prediction plots and NPZ exports shared by train and eval."""
from pathlib import Path
import numpy as np
import torch


@torch.no_grad()
def export_predictions(pred,batch,out,prefix,limit=2,threshold=.5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from brickbybrick.common.dataset import offsets_to_absolute
    from matplotlib.colors import ListedColormap,BoundaryNorm
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    arrays={k:v.detach().float().cpu().numpy() for k,v in pred.items()}
    prob=pred['occupancy'].float().sigmoid().detach().cpu().numpy()
    anchor=offsets_to_absolute(pred['anchor_offset'].float()).detach().cpu().numpy()
    saved=[]
    for i in range(min(limit,len(batch['structure_id']))):
        truth={k:batch[k][i].detach().cpu().numpy() for k in
               ['input','occupancy','brick_type','anchor_xyz','anchor_offset','valid_mask']}
        z=int(truth['occupancy'][0,:20,:20,:20].sum(axis=(1,2)).argmax())
        types=arrays['brick_type'][i].argmax(0)
        predicted_occ=prob[i,0]>=threshold
        foreground=truth['valid_mask'][z,:20,:20]
        # XY error avoids disguising XY error with the trivial Z-offset component.
        error=np.abs(arrays['anchor_offset'][i,:2,z,:20,:20]-
                     truth['anchor_offset'][:2,z,:20,:20]).mean(0)
        fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
        fields=[truth['input'][0,z,:20,:20],truth['occupancy'][0,z,:20,:20],
                predicted_occ[z,:20,:20],
                np.ma.masked_where(~foreground,truth['brick_type'][z,:20,:20]),
                np.ma.masked_where(~predicted_occ[z,:20,:20],types[z,:20,:20]),
                np.ma.masked_where(~foreground,error)]
        titles=['Input occupancy','Target occupancy','Predicted occupancy',
                'Target oriented type','Predicted oriented type','XY anchor MAE (grid units)']
        cmap=ListedColormap(plt.get_cmap('tab20')(np.linspace(0,1,14)))
        cmap.set_bad('#eeeeee')
        for j,(ax,field,title) in enumerate(zip(axes.flat,fields,titles)):
            kw={'cmap':'gray','vmin':0,'vmax':1} if j<3 else (
                {'cmap':cmap,'norm':BoundaryNorm(np.arange(-.5,14.5),14)} if j<5 else
                {'cmap':'magma','vmin':0})
            im=ax.imshow(field,origin='lower',**kw)
            ax.set(title=title,xlabel='x',ylabel='y')
            if j==5:fig.colorbar(im,ax=ax)
        fig.suptitle(f"{batch['structure_id'][i]} | z={z}")
        path=out/f'{prefix}_{i:02d}.png';fig.savefig(path,dpi=130);plt.close(fig)
        np.savez_compressed(out/f'{prefix}_{i:02d}.npz',**truth,
            pred_occupancy_probability=prob[i],pred_brick_type=types,
            pred_anchor_offset=arrays['anchor_offset'][i],pred_anchor_xyz=anchor[i])
        saved.append(path)
    return saved

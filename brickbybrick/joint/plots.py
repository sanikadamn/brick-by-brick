"""Original comparison plots plus raw joint class predictions for inspection."""
import numpy as np
from pathlib import Path
from brickbybrick.voxel.plots import export_predictions as original_export

def export_predictions(pred,batch,out,prefix,limit=2,threshold=.5):
    paths=original_export(pred,batch,out,prefix,limit,threshold)
    for i,_ in enumerate(paths):
        path=Path(out)/f'{prefix}_{i:02d}.npz'
        with np.load(path,allow_pickle=False) as d:arrays={k:d[k].copy() for k in d.files}
        arrays['target_joint_class']=batch['joint_class'][i].cpu().numpy()
        arrays['pred_joint_class']=pred['joint_logits'][i].argmax(0).detach().cpu().numpy()
        np.savez_compressed(path,**arrays)
    return paths

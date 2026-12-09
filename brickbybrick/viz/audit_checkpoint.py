"""Infer a single voxel object, decode brick votes, and audit geometry. No repair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from brickbybrick.common.brick_audit import voxel_grid,decode_votes,audit_bricks

def load_array(path,key):
    path=Path(path)
    if path.suffix=='.npy':return np.load(path,allow_pickle=False)
    with np.load(path,allow_pickle=False) as d:
        if key not in d:raise KeyError(f'{path} has keys {d.files}; choose --input-key/--reference-key explicitly')
        return d[key].copy()

def inference(checkpoint,grid,model_grid,device_name,precision,threads,require_joint85=False):
    import torch
    from brickbybrick.common.training_utils import resolve_device,autocast
    with Path(checkpoint).open('rb') as f:
        if f.read(80).startswith(b'version https://git-lfs.github.com'):
            raise ValueError('Checkpoint is a Git LFS pointer. Supply the real best.pt/last.pt from your training run.')
    cp=torch.load(checkpoint,map_location='cpu',weights_only=False)
    tag=cp.get('representation')
    if require_joint85 and tag!='joint85_v1':
        raise ValueError('Expected a Joint85 checkpoint for the selected brick model')
    if tag=='joint85_v1':
        from brickbybrick.joint.model import JointBrickUNet as Net
    elif tag is None:
        from brickbybrick.common.backbone import BrickUNet as Net
    else:raise ValueError(f'Unsupported representation {tag}')
    torch.set_num_threads(threads);device=resolve_device(device_name,precision)
    model=Net(**cp['model_config']).to(device);model.load_state_dict(cp['model']);model.eval()
    g=model_grid or grid.shape[0]
    x=np.zeros((g,g,g),dtype=np.float32);x[:20,:20,:20]=grid[:20,:20,:20]
    with torch.inference_mode(),autocast(device,precision):
        pred=model(torch.from_numpy(x[None,None]).to(device))
    prob=pred['occupancy'][0,0].float().sigmoid().cpu().numpy()
    types=pred['brick_type'][0].argmax(0).cpu().numpy()
    offsets=pred['anchor_offset'][0].float().cpu().numpy()
    meta=dict(checkpoint=str(Path(checkpoint).resolve()),representation=tag or 'original',
        checkpoint_epoch=cp.get('next_epoch'),model_grid=g,model_config=cp['model_config'],
        precision=precision,device=str(device))
    return prob,types,offsets,meta

def save_results(out,bricks,decoding,invalid,summary,detail,arrays,provenance,raw,plot=True):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(dict(summary=summary,decoding=decoding,
        provenance=provenance,geometry=detail),indent=2,allow_nan=False))
    (out/'bricks.json').write_text(json.dumps(bricks,indent=2))
    fields=['id','type_id','size_x','size_y','size_z','anchor_x','anchor_y','anchor_z','votes','vote_fraction','mean_occupancy_probability']
    with (out/'bricks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(bricks)
    (out/'bricks.txt').write_text(''.join(f"{b['size_x']}x{b['size_y']} ({b['anchor_x']},{b['anchor_y']},{b['anchor_z']})\n" for b in bricks))
    inventory={}
    for b in bricks:
        key=f"{min(b['size_x'],b['size_y'])}x{max(b['size_x'],b['size_y'])}"
        inventory[key]=inventory.get(key,0)+1
    (out/'parts_inventory.json').write_text(json.dumps(inventory,indent=2))
    with (out/'invalid_votes.jsonl').open('w') as f:
        for v in invalid:f.write(json.dumps(v)+'\n')
    np.savez_compressed(out/'audit_arrays.npz',**arrays)
    np.savez_compressed(out/'raw_prediction.npz',**raw)
    for name in ('missing','overlap','extra','bbox_empty','cavity'):
        with (out/f'{name}_voxels.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['x','y','z'])
            writer.writerows(np.argwhere(arrays[name+'_mask'])[:,::-1].tolist())
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        score=(arrays['missing_mask']|arrays['overlap_mask']|arrays['extra_mask']).sum(axis=(1,2))
        z=int(score.argmax()) if score.any() else int(arrays['reference'].sum(axis=(1,2)).argmax())
        fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
        for ax,key,title in zip(axes.flat,['reference','assembled_occupancy','coverage_count','missing_mask','overlap_mask','cavity_mask'],
            ['Required occupancy','Union of decoded bricks','Coverage multiplicity','Missing required voxels','Overlap voxels','Enclosed cavities']):
            im=ax.imshow(arrays[key][z],origin='lower',vmin=0,cmap='viridis');fig.colorbar(im,ax=ax)
            ax.set(title=title,xlabel='x',ylabel='y')
        fig.suptitle(f'Geometry audit: layer z={z}; no overlap repair applied')
        fig.savefig(out/'audit_slice.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input',type=Path,help='Binary .npy or prepared .npz')
    source.add_argument('--data',type=Path,help='Prepared dataset directory; select split/index')
    source.add_argument('--saved-prediction',type=Path,help='Existing prediction_plots NPZ; audit without torch')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--require-joint85',action='store_true',help='Require a Joint85 checkpoint for inference')
    p.add_argument('--input-key',default='input')
    p.add_argument('--reference-key',default=None,help='Optional required occupancy key in same NPZ, e.g. occupancy')
    p.add_argument('--split',choices=['train','val','test'],default='test')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--min-votes',type=int,default=1)
    p.add_argument('--model-grid',type=int,choices=[20,32],default=None)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp32')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--no-plot',action='store_true')
    a=p.parse_args()
    if a.threads<1 or a.index<0 or not 0<a.threshold<1 or a.min_votes<1:p.error('Invalid argument range')
    if a.out.exists() and any(a.out.iterdir()):p.error('Output directory must be empty')
    row=None
    if a.data:
        rows=[json.loads(s) for s in (a.data/f'{a.split}.jsonl').read_text().splitlines() if s]
        if a.index>=len(rows):p.error(f'Index must be less than {len(rows)}')
        row=rows[a.index];source_path=a.data/row['file']
    else:source_path=a.input or a.saved_prediction
    grid=voxel_grid(load_array(source_path,a.input_key))
    reference=grid if a.reference_key is None else voxel_grid(load_array(source_path,a.reference_key))
    if a.saved_prediction:
        if a.checkpoint:p.error('--saved-prediction cannot be combined with --checkpoint')
        prob=load_array(source_path,'pred_occupancy_probability')
        types=load_array(source_path,'pred_brick_type');offsets=load_array(source_path,'pred_anchor_offset')
        meta=dict(representation='saved_dense_prediction',checkpoint=None)
    else:
        if not a.checkpoint:p.error('--checkpoint is required for model inference')
        prob,types,offsets,meta=inference(a.checkpoint,grid,a.model_grid,a.device,a.precision,a.threads,a.require_joint85)
    bricks,decoding,invalid=decode_votes(prob,types,offsets,a.threshold,a.min_votes)
    summary,detail,arrays=audit_bricks(bricks,reference)
    meta.update(source=str(source_path.resolve()),structure_id=None if row is None else row['structure_id'],
        required_occupancy=a.reference_key or a.input_key,input_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
        caveat='Stud-contact graph is geometric only, not a force/stability or assembly-order proof')
    raw=dict(input=grid[None],occupancy=reference[None],pred_occupancy_probability=prob,
        pred_brick_type=types,pred_anchor_offset=offsets)
    save_results(a.out,bricks,decoding,invalid,summary,detail,arrays,meta,raw,not a.no_plot)
    print(json.dumps(dict(summary=summary,decoding=decoding),indent=2))
    print(f'Reports and brick list: {a.out.resolve()}')
if __name__=='__main__':main()

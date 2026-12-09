"""NumPy-only voxel-vote decoding and discrete brick geometry audit."""
from collections import Counter,defaultdict,deque
from itertools import combinations
import numpy as np
from brickbybrick.core import FOOTPRINTS

def voxel_grid(array):
    a=np.asarray(array)
    while a.ndim>3 and a.shape[0]==1:a=a[0]
    if a.shape not in ((20,20,20),(32,32,32)):raise ValueError('Expected [Z,Y,X] or singleton leading channels; grid 20 or 32')
    if not np.isfinite(a).all() or not np.isin(a,[0,1]).all():raise ValueError('Input/reference must be binary occupancy')
    if a.shape[0]==32:
        padding=a.copy();padding[:20,:20,:20]=0
        if padding.any():raise ValueError('Nonempty voxels outside native 20-cube domain')
    return a.astype(bool)

def decode_votes(probability,types,offsets,threshold=.5,min_votes=1):
    """Each predicted-occupied voxel votes for ONE brick. No overlap suppression."""
    if not 0<threshold<1 or min_votes<1:raise ValueError('Invalid threshold/min_votes')
    p=np.asarray(probability)
    if p.ndim==4 and p.shape[0]==1:p=p[0]
    t=np.asarray(types);d=np.asarray(offsets)
    if p.ndim!=3 or p.shape!=t.shape or d.shape!=(3,*p.shape) or min(p.shape)<20:
        raise ValueError('Bad prediction shapes')
    p=p[:20,:20,:20];t=t[:20,:20,:20];d=d[:,:20,:20,:20]
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Occupancy probabilities must lie in [0,1]')
    groups=defaultdict(list);invalid=[]
    for z,y,x in np.argwhere(p>=threshold):
        xyz=np.array([x,y,z]);off=d[:,z,y,x];type_value=t[z,y,x]
        reason=None;anchor=None;tid=None
        if not np.isfinite(type_value) or type_value!=int(type_value) or not 0<=type_value<len(FOOTPRINTS):reason='invalid_type'
        elif not np.isfinite(off).all() or np.any(np.abs(off)>1000000):reason='invalid_offset'
        else:
            tid=int(type_value);sx,sy=FOOTPRINTS[tid]
            # NumPy ties-to-even rounding, same convention as torch.round.
            anchor=xyz+np.rint(off).astype(np.int64);ax,ay,az=map(int,anchor)
            if ax<0 or ay<0 or az<0 or ax+sx>20 or ay+sy>20 or az>=20:reason='out_of_bounds'
            elif az!=z or not ax<=x<ax+sx or not ay<=y<ay+sy:reason='voter_outside_its_brick'
        if reason:
            invalid.append(dict(voxel_xyz=xyz.tolist(),reason=reason,
                type_id=tid,anchor_xyz=None if anchor is None else anchor.tolist()))
        else:groups[(tid,*map(int,anchor))].append(float(p[z,y,x]))
    bricks=[];dropped=0
    for key,votes in sorted(groups.items(),key=lambda kv:(kv[0][3],kv[0][2],kv[0][1],kv[0][0])):
        if len(votes)<min_votes:dropped+=1;continue
        tid,x,y,z=key;sx,sy=FOOTPRINTS[tid]
        bricks.append(dict(id=len(bricks),type_id=tid,size_x=sx,size_y=sy,size_z=1,
            anchor_x=x,anchor_y=y,anchor_z=z,votes=len(votes),vote_fraction=len(votes)/(sx*sy),
            mean_occupancy_probability=float(np.mean(votes))))
    info=dict(predicted_occupied_voxels=int((p>=threshold).sum()),invalid_vote_count=len(invalid),
              invalid_vote_reasons=dict(Counter(r['reason'] for r in invalid)),
              unique_valid_candidates_before_filter=len(groups),candidates_removed_by_min_votes=dropped,
              accepted_bricks=len(bricks),threshold=threshold,min_votes=min_votes,
              rounding='nearest integer, ties to even',deduplication='same oriented type and XYZ anchor')
    return bricks,info,invalid

def components(mask):
    """6-neighbour components of a boolean volume; empty components touching edges are exterior."""
    labels=np.zeros(mask.shape,dtype=np.int32);records=[]
    for start in np.argwhere(mask):
        start=tuple(map(int,start))
        if labels[start]:continue
        cid=len(records)+1;labels[start]=cid;q=deque([start]);coords=[];boundary=False
        while q:
            v=q.popleft();coords.append(v)
            if any(v[k]==0 or v[k]==mask.shape[k]-1 for k in range(3)):boundary=True
            for k in range(3):
                for sign in (-1,1):
                    n=list(v);n[k]+=sign
                    if 0<=n[k]<mask.shape[k]:
                        n=tuple(n)
                        if mask[n] and not labels[n]:labels[n]=cid;q.append(n)
        a=np.asarray(coords)
        records.append(dict(component_id=cid,voxel_count=len(coords),touches_domain_boundary=boundary,
            bbox_min_xyz=a.min(0)[::-1].tolist(),bbox_max_xyz_inclusive=a.max(0)[::-1].tolist()))
    return labels,records

def audit_bricks(bricks,reference):
    ref=voxel_grid(reference)[:20,:20,:20];coverage=np.zeros(ref.shape,dtype=np.int32)
    owners=defaultdict(list);n=len(bricks)
    for i,b in enumerate(bricks):
        if b['id']!=i:raise ValueError('Brick IDs must be sequential')
        sx,sy,x,y,z=(int(b[k]) for k in ('size_x','size_y','anchor_x','anchor_y','anchor_z'))
        if (sx,sy) not in FOOTPRINTS or min(x,y,z)<0 or x+sx>20 or y+sy>20 or z>=20:raise ValueError('Invalid brick geometry')
        for yy in range(y,y+sy):
            for xx in range(x,x+sx):owners[(z,yy,xx)].append(i);coverage[z,yy,xx]+=1
    overlap_pairs=Counter();contact_pairs=Counter()
    for (z,y,x),ids in owners.items():
        overlap_pairs.update(combinations(ids,2))
        for below in ids:
            for above in owners.get((z+1,y,x),[]):contact_pairs[(below,above)]+=1
    overlapping=set(i for pair in overlap_pairs for i in pair)
    edges=[dict(lower_brick_id=a,upper_brick_id=b,shared_stud_cells=v) for (a,b),v in sorted(contact_pairs.items())]
    graph=[set() for _ in bricks]
    for a,b in contact_pairs:graph[a].add(b);graph[b].add(a)
    visited=set();groups=[]
    for i in range(n):
        if i in visited:continue
        visited.add(i);q=[i];members=[]
        while q:
            node=q.pop();members.append(node)
            for other in graph[node]-visited:visited.add(other);q.append(other)
        grounded=any(bricks[j]['anchor_z']==0 for j in members)
        groups.append(dict(component_id=len(groups),brick_ids=sorted(members),
                           brick_count=len(members),touches_baseplate=grounded))
    union=coverage>0;missing=ref&~union;extra=union&~ref;overlap=coverage>1
    empty_labels,empty_regions=components(~union)
    cavity_ids=[r['component_id'] for r in empty_regions if not r['touches_domain_boundary']]
    cavities=np.isin(empty_labels,cavity_ids)
    used=np.argwhere(union);bbox_empty=np.zeros_like(union)
    bbox=None
    if len(used):
        low=used.min(0);high=used.max(0);region=tuple(slice(int(a),int(b)+1) for a,b in zip(low,high))
        bbox_empty[region]=~union[region]
        bbox=dict(min_xyz=low[::-1].tolist(),max_xyz_inclusive=high[::-1].tolist())
    summary=dict(brick_count=n,overlapping_brick_count=len(overlapping),
        overlapping_pair_count=len(overlap_pairs),overlap_voxel_count=int(overlap.sum()),
        excess_occupancy_count=int(np.maximum(coverage-1,0).sum()),
        reference_voxel_count=int(ref.sum()),covered_reference_voxels=int((ref&union).sum()),
        missing_required_voxels=int(missing.sum()),extra_voxels_outside_reference=int(extra.sum()),
        assembled_voxel_count=int(union.sum()),empty_voxels_in_domain=int((~union).sum()),
        empty_voxels_in_brick_bounding_box=int(bbox_empty.sum()),brick_bounding_box=bbox,
        enclosed_cavity_count=len(cavity_ids),enclosed_cavity_voxels=int(cavities.sum()),
        stud_connected_components=len(groups),all_bricks_stud_connected=(n>0 and len(groups)==1),
        isolated_brick_count=sum(not g for g in graph),
        bricks_without_path_to_baseplate=sum(g['brick_count'] for g in groups if not g['touches_baseplate']),
        connectivity_on_overlap_free_geometry=not bool(overlapping))
    detail=dict(overlapping_brick_ids=sorted(overlapping),overlap_pairs=[dict(brick_a=a,brick_b=b,shared_voxels=v)
        for (a,b),v in sorted(overlap_pairs.items())],stud_edges=edges,components=groups,
        enclosed_cavities=[r for r in empty_regions if r['component_id'] in cavity_ids])
    arrays=dict(reference=ref,coverage_count=coverage,assembled_occupancy=union,overlap_mask=overlap,
        missing_mask=missing,extra_mask=extra,bbox_empty_mask=bbox_empty,cavity_mask=cavities,empty_component_labels=empty_labels)
    return summary,detail,arrays

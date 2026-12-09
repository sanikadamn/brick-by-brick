import unittest
import numpy as np
from brickbybrick.core import encode
from brickbybrick.common.brick_audit import decode_votes,audit_bricks,voxel_grid

def b(i,sx,sy,x,y,z):return dict(id=i,size_x=sx,size_y=sy,anchor_x=x,anchor_y=y,anchor_z=z)
class AuditTests(unittest.TestCase):
    def test_perfect_decode_deduplicates_votes(self):
        d=encode([(2,4,3,5,0),(2,4,3,5,1)])
        bricks,info,bad=decode_votes(d['occupancy'][0],d['brick_type'],d['anchor_offset'])
        self.assertEqual(len(bricks),2);self.assertEqual(bricks[0]['votes'],8);self.assertFalse(bad)
        report,_,_=audit_bricks(bricks,d['occupancy'])
        self.assertEqual(report['missing_required_voxels'],0)
        self.assertEqual(report['overlapping_brick_count'],0)
        self.assertEqual(report['stud_connected_components'],1)
    def test_overlap_bricks_pairs_voxels_are_different(self):
        bricks=[b(0,2,2,0,0,0),b(1,2,2,1,0,0),b(2,1,1,1,0,0)]
        r,details,_=audit_bricks(bricks,np.zeros((20,20,20)))
        self.assertEqual(r['overlapping_brick_count'],3)
        self.assertEqual(r['overlapping_pair_count'],3)
        self.assertEqual(r['overlap_voxel_count'],2)
        self.assertEqual(r['excess_occupancy_count'],3)
        self.assertFalse(r['connectivity_on_overlap_free_geometry'])
    def test_missing_and_extra(self):
        ref=np.zeros((20,20,20));ref[0,0,:2]=1
        r,_,_=audit_bricks([b(0,2,1,1,0,0)],ref)
        self.assertEqual(r['missing_required_voxels'],1);self.assertEqual(r['extra_voxels_outside_reference'],1)
    def test_side_contact_is_not_stud_connection(self):
        r,_,_=audit_bricks([b(0,1,1,0,0,0),b(1,1,1,1,0,0)],np.zeros((20,20,20)))
        self.assertEqual(r['stud_connected_components'],2)
        self.assertEqual(r['bricks_without_path_to_baseplate'],0)
    def test_floating_and_corner_contact(self):
        r,_,_=audit_bricks([b(0,1,1,0,0,0),b(1,1,1,1,1,1)],np.zeros((20,20,20)))
        self.assertEqual(r['stud_connected_components'],2)
        self.assertEqual(r['bricks_without_path_to_baseplate'],1)
    def test_enclosed_cavity_and_open_hole(self):
        bricks=[]
        for z in range(1,4):
            for y in range(1,4):
                for x in range(1,4):
                    if (x,y,z)!=(2,2,2):bricks.append(b(len(bricks),1,1,x,y,z))
        r,_,_=audit_bricks(bricks,np.zeros((20,20,20)))
        self.assertEqual(r['enclosed_cavity_count'],1);self.assertEqual(r['enclosed_cavity_voxels'],1)
        bricks=[v for v in bricks if (v['anchor_x'],v['anchor_y'],v['anchor_z'])!=(2,2,3)]
        for i,v in enumerate(bricks):v['id']=i
        r,_,_=audit_bricks(bricks,np.zeros((20,20,20)))
        self.assertEqual(r['enclosed_cavity_count'],0)
    def test_empty_design(self):
        r,_,_=audit_bricks([],np.ones((20,20,20)))
        self.assertEqual(r['missing_required_voxels'],8000)
        self.assertEqual(r['empty_voxels_in_domain'],8000)
        self.assertEqual(r['enclosed_cavity_count'],0)
        self.assertFalse(r['all_bricks_stud_connected'])
    def test_invalid_anchor_is_reported(self):
        d=encode([(1,1,0,0,0)])
        for offset,reason in [([-1,0,0],'out_of_bounds'),([1,0,0],'voter_outside_its_brick')]:
            d['anchor_offset'][:,0,0,0]=offset
            bricks,_,bad=decode_votes(d['occupancy'][0],d['brick_type'],d['anchor_offset'])
            self.assertFalse(bricks);self.assertEqual(bad[0]['reason'],reason)
    def test_min_votes_explicit_filter(self):
        d=encode([(1,1,0,0,0)])
        bricks,info,_=decode_votes(d['occupancy'][0],d['brick_type'],d['anchor_offset'],min_votes=2)
        self.assertFalse(bricks);self.assertEqual(info['candidates_removed_by_min_votes'],1)
    def test_same_anchor_different_sizes_not_deduplicated(self):
        d=encode([(2,1,0,0,0)]);d['brick_type'][0,0,0]=0
        bricks,_,_=decode_votes(d['occupancy'][0],d['brick_type'],d['anchor_offset'])
        self.assertEqual(len(bricks),2)
        r,_,_=audit_bricks(bricks,d['occupancy']);self.assertEqual(r['overlapping_brick_count'],2)
    def test_invalid_padding_rejected(self):
        a=np.zeros((32,32,32));a[31,0,0]=1
        with self.assertRaises(ValueError):voxel_grid(a)
if __name__=='__main__':unittest.main()

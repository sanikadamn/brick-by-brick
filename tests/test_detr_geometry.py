import unittest
import numpy as np
from brickbybrick.core import encode, FOOTPRINTS
from brickbybrick.detr.geometry import target_from_arrays, transform_xy, decode_queries, match_cost, set_metrics
from brickbybrick.common.brick_audit import audit_bricks
from brickbybrick.common.shrink_bricks import shrink_bricks


class DetrGeometryTests(unittest.TestCase):
    def test_target_roundtrip_original_and_dense_fallback(self):
        sample = encode([(2,4,1,2,0),(1,1,7,8,3)], grid=32)
        original = target_from_arrays(sample)
        del sample['bricks']
        recovered = target_from_arrays(sample)
        self.assertEqual(set(map(tuple,original[0])), set(map(tuple,recovered[0])))

    def test_reject_inconsistent_target(self):
        sample = encode([(1,1,0,0,0)])
        sample['occupancy'][0,2,2,2] = 1
        with self.assertRaises(ValueError): target_from_arrays(sample)

    def test_rotation_and_flip_match_rasterization(self):
        bricks = np.array([(2,4,1,3,0),(6,1,5,12,2),(1,1,19,19,3)])
        occupancy = encode([tuple(b) for b in bricks])['occupancy'][0]
        for k in range(4):
            for flip in (False,True):
                grid, transformed = transform_xy(occupancy, bricks, k, flip)
                expected = encode([tuple(b) for b in transformed])['occupancy'][0]
                np.testing.assert_array_equal(grid, expected)

    def test_hungarian_assignment_not_row_greedy(self):
        rows, cols = match_cost([[1,2],[1.1,100]])
        self.assertEqual(dict(zip(rows,cols)), {0:1,1:0})
        with self.assertRaises(ValueError): match_cost(np.zeros((1,2)))
        self.assertEqual(len(match_cost(np.empty((3,0)))[0]), 0)

    def test_query_order_does_not_change_set_metrics(self):
        types = np.full((3,15), -20.)
        anchors = np.full((3,3,20), -20.)
        types[0,9]=20; types[1,0]=20; types[2,14]=20
        for q, xyz in enumerate([(1,2,0),(5,6,1),(0,0,0)]):
            for axis, position in enumerate(xyz): anchors[q,axis,position]=20
        targets = np.array([(2,2,1,2,0),(1,1,5,6,1)])
        first = decode_queries(types, anchors)
        second = decode_queries(types[::-1], anchors[::-1])
        self.assertEqual(set_metrics(first, targets),set_metrics(second,targets))
        self.assertEqual(set_metrics(first,targets)['tp'],2)

    def test_type_conditioned_anchors_stay_in_bounds(self):
        for tid,(sx,sy) in enumerate(FOOTPRINTS):
            types = np.full((1,15),-20.); types[0,tid]=20
            anchors = np.tile(np.arange(20,dtype=float),(1,3,1))
            b = decode_queries(types,anchors)[0]
            self.assertEqual(b['anchor_x'],20-sx)
            self.assertEqual(b['anchor_y'],20-sy)
            self.assertEqual(b['anchor_z'],19)
            audit_bricks([b],np.zeros((20,20,20)))

    def test_raw_duplicates_are_counted_and_repair_compatible(self):
        types = np.full((2,15),-20.);types[:,0]=20
        anchors = np.zeros((2,3,20));anchors[:,:,0]=20
        bricks = decode_queries(types,anchors)
        self.assertEqual(len(bricks),2)
        metrics=set_metrics(bricks,np.array([(1,1,0,0,0)]))
        self.assertEqual(metrics['tp'],1);self.assertEqual(metrics['duplicate_bricks'],1)
        report,_,_=audit_bricks(bricks,np.zeros((20,20,20)))
        self.assertEqual(report['overlapping_brick_count'],2)
        repaired,_=shrink_bricks(bricks,priority='largest')
        self.assertEqual(len(repaired),1)

    def test_no_object_and_threshold(self):
        anchors=np.zeros((1,3,20));types=np.zeros((1,15));types[0,14]=2
        self.assertEqual(decode_queries(types,anchors,0),[])
        types[0,0]=3
        self.assertEqual(decode_queries(types,anchors,.99),[])
        self.assertEqual(len(decode_queries(types,anchors,0)),1)
        with self.assertRaises(ValueError):decode_queries(types,anchors,2)

    def test_empty_set_and_invalid_logits(self):
        arrays=dict(occupancy=np.zeros((1,20,20,20)),bricks=np.empty((0,5)))
        self.assertEqual(target_from_arrays(arrays)[0].shape,(0,5))
        types=np.zeros((1,15));types[0,0]=np.nan
        with self.assertRaises(ValueError):decode_queries(types,np.zeros((1,3,20)))


if __name__=='__main__':unittest.main()

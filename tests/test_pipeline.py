import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from brickbybrick.core import FOOTPRINTS,TYPE_TO_ID,encode,parse_bricks,validate,geometry_hash,decode_targets
from brickbybrick.voxel.prepare import prepare
from brickbybrick.voxel.validate_data import check


def row(sid,oid,text,split='train'):
    return dict(structure_id=sid,object_id=oid,category_id='synthetic',
                bricks=text,source_split=split,captions=[])


class EncodingTests(unittest.TestCase):
    def test_exact_axes_and_anchor(self):
        d=encode(parse_bricks('2x4 (3,5,7)'))
        self.assertEqual(d['occupancy'].sum(),8)
        expected={(7,y,x) for y in range(5,9) for x in range(3,5)}
        self.assertEqual({tuple(v) for v in np.argwhere(d['valid_mask'])},expected)
        np.testing.assert_array_equal(d['anchor_xyz'][:,7,8,4],[3,5,7])
        np.testing.assert_array_equal(d['anchor_offset'][:,7,8,4],[-1,-3,0])
        self.assertEqual(d['brick_type'][7,8,4],TYPE_TO_ID[(2,4)])
        self.assertTrue(validate(d))

    def test_background(self):
        d=encode([(1,1,0,0,0)])
        self.assertEqual(d['brick_type'][0,0,1],-100)
        np.testing.assert_array_equal(d['anchor_xyz'][:,0,0,1],[-1,-1,-1])
        np.testing.assert_array_equal(d['anchor_offset'][:,0,0,1],[0,0,0])
        self.assertFalse(d['valid_mask'][0,0,1])

    def test_inventory_and_orientation(self):
        self.assertEqual(len(FOOTPRINTS),14)
        self.assertEqual(len({tuple(sorted(p)) for p in FOOTPRINTS}),8)
        for sx,sy in FOOTPRINTS:
            with self.subTest(footprint=(sx,sy)):
                d=encode([(sx,sy,20-sx,20-sy,19)])
                self.assertEqual(d['occupancy'].sum(),sx*sy)
                self.assertTrue(validate(d))
        self.assertNotEqual(TYPE_TO_ID[(2,4)],TYPE_TO_ID[(4,2)])

    def test_adjacent_same_type_distinct_instances(self):
        d=encode([(2,1,0,0,0),(2,1,2,0,0)])
        self.assertEqual(d['brick_type'][0,0,1],d['brick_type'][0,0,2])
        self.assertNotEqual(d['instance_id'][0,0,1],d['instance_id'][0,0,2])
        self.assertEqual(len(decode_targets(d)),2)

    def test_professor_example(self):
        a=encode([(2,1,0,0,0),(2,1,0,1,0)])
        b=encode([(1,2,0,0,0),(1,2,1,0,0)])
        np.testing.assert_array_equal(a['input'],b['input'])
        self.assertEqual(geometry_hash(a),geometry_hash(b))
        self.assertFalse(np.array_equal(a['brick_type'],b['brick_type']))
        self.assertFalse(np.array_equal(a['anchor_xyz'],b['anchor_xyz']))

    def test_parse_whitespace_and_sort(self):
        a=parse_bricks('2x1 (0,0,1)\n 1 × 2 ( 2, 3, 0 )\n')
        self.assertEqual(a,[(1,2,2,3,0),(2,1,0,0,1)])

    def test_reject_malformed(self):
        for text in ['', 'not a brick','1x2 (0,0,0) ...','1x2 (0,0,0) junk 1x1 (4,0,0)',
                     '1x2 (0.5,0,0)','1x2 (0,0,0)\n[TRUNCATED]']:
            with self.subTest(text=text),self.assertRaises(ValueError):
                parse_bricks(text)

    def test_reject_bounds_and_unknown(self):
        for brick in [(1,2,-1,0,0),(1,2,0,19,0),(2,1,19,0,0),(1,1,0,0,20),
                      (3,3,0,0,0),(0,1,0,0,0),(1,1,0.,0,0)]:
            with self.subTest(brick=brick),self.assertRaises(ValueError):
                encode([brick])

    def test_reject_overlap_and_empty(self):
        with self.assertRaises(ValueError):
            encode([(2,2,0,0,0),(1,1,1,1,0)])
        with self.assertRaises(ValueError):
            encode([])
        # Touching footprints on different layers are valid.
        self.assertTrue(validate(encode([(2,2,0,0,0),(2,2,0,0,1)])))

    def test_padding_preserves_native_geometry(self):
        bricks=[(2,4,4,5,2)]
        a,b=encode(bricks),encode(bricks,32)
        self.assertEqual(geometry_hash(a),geometry_hash(b))
        self.assertEqual(int(a['occupancy'].sum()),int(b['occupancy'].sum()))
        self.assertTrue(validate(b))
        with self.assertRaises(ValueError):
            encode(bricks,16)

    def test_corruption_is_detected(self):
        for key in ('anchor_xyz','anchor_offset','brick_type','instance_id'):
            d=encode([(2,2,0,0,0)])
            d[key].flat[0]=99
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate(d)

    def test_npz_round_trip(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'sample.npz'
            np.savez_compressed(f,**encode([(2,4,1,2,3)]))
            with np.load(f,allow_pickle=False) as d:
                self.assertTrue(validate(d))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.rows=[row('a','object1','2x1 (0,0,0)\n2x1 (0,1,0)'),
                   row('b','object1','1x2 (0,0,0)\n1x2 (1,0,0)'),
                   row('c','object2','2x2 (0,0,0)','test'),
                   row('d','object1','1x1 (8,8,0)'),
                   row('e','object3','1x4 (10,10,0)'),
                   row('f','object4','1x6 (11,10,0)')]

    def tearDown(self):
        self.tmp.cleanup()

    def run_prepare(self,rows=None,name='out',**kwargs):
        raw=self.root/f'{name}.jsonl'
        raw.write_text(''.join(json.dumps(r)+'\n' for r in (self.rows if rows is None else rows)))
        with contextlib.redirect_stdout(io.StringIO()):
            meta=prepare(raw,self.root/name,**kwargs)
        return self.root/name,meta

    def test_canonical_and_transitive_split(self):
        root,m=self.run_prepare(val_fraction=0.)
        self.assertEqual(m['raw_rows'],6)
        self.assertEqual(m['prepared_rows'],4)
        self.assertEqual(m['ambiguous_geometry_groups'],1)
        self.assertEqual(m['official_train_rows_moved_to_test'],3)
        test=[json.loads(s) for s in (root/'test.jsonl').read_text().splitlines()]
        self.assertEqual({r['structure_id'] for r in test},{'c','d'})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check(root),4)

    def test_all_policy_preserves_alternatives(self):
        root,m=self.run_prepare(layout_policy='all')
        self.assertEqual(m['prepared_rows'],6)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check(root),6)

    def test_order_invariant_selection(self):
        a,_=self.run_prepare(name='one')
        b,_=self.run_prepare(rows=list(reversed(self.rows)),name='two')
        for split in ('train','val','test'):
            self.assertEqual((a/f'{split}.jsonl').read_text(),(b/f'{split}.jsonl').read_text())

    def test_duplicate_id_fails(self):
        with self.assertRaises(ValueError):
            self.run_prepare(rows=[self.rows[0],self.rows[0]])

    def test_invalid_row_names_source(self):
        with self.assertRaisesRegex(ValueError,'broken'):
            self.run_prepare(rows=[row('broken','obj','2x4 (19,19,0)')])

    def test_never_overwrites(self):
        self.run_prepare()
        with self.assertRaises(FileExistsError):
            self.run_prepare()

    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch not installed')
    def test_torch_batch_loss_backward_and_corruption(self):
        import torch
        from brickbybrick.common.dataset import make_loader,dense_losses,offsets_to_absolute,BrickVoxelDataset
        root,_=self.run_prepare(val_fraction=0.)
        batch=next(iter(make_loader(root,batch_size=2)))
        self.assertEqual(batch['input'].shape,(2,1,20,20,20))
        self.assertEqual(batch['brick_type'].dtype,torch.int64)
        self.assertEqual(batch['anchor_xyz'].shape,(2,3,20,20,20))
        pred=dict(occupancy=torch.randn(2,1,20,20,20,requires_grad=True),
                  brick_type=torch.randn(2,14,20,20,20,requires_grad=True),
                  anchor_offset=torch.randn(2,3,20,20,20,requires_grad=True))
        loss=dense_losses(pred,batch)['total']
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in pred.values()))
        absolute=offsets_to_absolute(batch['anchor_offset'])
        mask=batch['valid_mask'][:,None].expand_as(absolute)
        torch.testing.assert_close(absolute[mask],batch['anchor_xyz'][mask])
        clean=BrickVoxelDataset(root)[0]
        corrupt=BrickVoxelDataset(root,drop_probability=1.)[0]
        self.assertEqual(float(corrupt['input'].sum()),0.)
        torch.testing.assert_close(clean['occupancy'],corrupt['occupancy'])
        torch.testing.assert_close(clean['anchor_offset'],corrupt['anchor_offset'])


if __name__=='__main__':
    unittest.main()

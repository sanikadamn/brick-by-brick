import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from brickbybrick.core import FOOTPRINTS,encode
from brickbybrick.joint.encoding import TABLE,START,encode_joint,decode_joint
from brickbybrick.joint.prepare import convert

class EncodingTests(unittest.TestCase):
    def test_all_85_positions_roundtrip(self):
        seen=set()
        for sx,sy in FOOTPRINTS:
            d=encode([(sx,sy,3,4,2)])
            labels=encode_joint(d['brick_type'],d['anchor_offset'],d['valid_mask'])
            types,offsets=decode_joint(labels)
            np.testing.assert_array_equal(types,d['brick_type'])
            np.testing.assert_array_equal(offsets,d['anchor_offset'])
            seen.update(labels[d['valid_mask']].tolist())
        self.assertEqual(seen,set(range(85)))
        self.assertEqual(len(set(map(tuple,TABLE))),85)
    def test_known_example_and_padding(self):
        d=encode([(2,4,3,5,7)],32)
        j=encode_joint(d['brick_type'],d['anchor_offset'],d['valid_mask'])
        self.assertEqual(j[7,8,4],START[10]+3*2+1)
        self.assertEqual(j[31,31,31],-100)
        np.testing.assert_array_equal(TABLE[j[7,8,4]],[10,1,3])
    def test_invalid_offset_fails(self):
        for bad in ([1,0,0],[-2,0,0],[0,0,1],[.5,0,0]):
            d=encode([(2,1,0,0,0)])
            off=d['anchor_offset'].astype(float);off[:,0,0,0]=bad
            with self.assertRaises(ValueError):encode_joint(d['brick_type'],off,d['valid_mask'])
    def test_background_only(self):
        t=np.full((20,20,20),-100)
        j=encode_joint(t,np.zeros((3,20,20,20)),np.zeros_like(t,dtype=bool))
        np.testing.assert_array_equal(j,t)
    def test_alternative_layouts_remain_distinct(self):
        a=encode([(2,1,0,0,0),(2,1,0,1,0)])
        b=encode([(1,2,0,0,0),(1,2,1,0,0)])
        np.testing.assert_array_equal(a['input'],b['input'])
        ja=encode_joint(a['brick_type'],a['anchor_offset'],a['valid_mask'])
        jb=encode_joint(b['brick_type'],b['anchor_offset'],b['valid_mask'])
        self.assertFalse(np.array_equal(ja,jb))
    def test_materialize_does_not_change_original(self):
        with tempfile.TemporaryDirectory() as t:
            src=Path(t)/'source';src.mkdir();(src/'samples').mkdir()
            d=encode([(2,4,3,5,0)]);np.savez_compressed(src/'samples/0.npz',**d)
            before=(src/'samples/0.npz').read_bytes()
            (src/'metadata.json').write_text('{}')
            (src/'train.jsonl').write_text(json.dumps({'file':'samples/0.npz'})+'\n')
            for s in ('val','test'):(src/f'{s}.jsonl').write_text('')
            dest=Path(t)/'joint';convert(src,dest)
            self.assertEqual(before,(src/'samples/0.npz').read_bytes())
            with np.load(dest/'samples/0.npz') as data:
                for key,value in d.items():np.testing.assert_array_equal(value,data[key])
                self.assertIn('joint_class',data.files)
            with self.assertRaises(FileExistsError):convert(src,dest)
            with self.assertRaises(ValueError):convert(src,src/'nested')

HAS_TORCH=importlib.util.find_spec('torch') is not None
@unittest.skipUnless(HAS_TORCH,'PyTorch unavailable')
class TorchTests(unittest.TestCase):
    def test_shapes_decode_gradients_and_loss(self):
        import torch
        from brickbybrick.joint.model import JointBrickUNet
        from brickbybrick.joint.losses import JointVoxelLoss
        torch.set_num_threads(2)
        d=encode([(2,4,3,5,0)])
        batch={k:torch.from_numpy(d[k].copy())[None] for k in ('input','occupancy','brick_type','anchor_offset','valid_mask')}
        batch['input']=batch['input'].float();batch['occupancy']=batch['occupancy'].float()
        batch['brick_type']=batch['brick_type'].long()
        batch['joint_class']=torch.from_numpy(encode_joint(d['brick_type'],d['anchor_offset'],d['valid_mask']))[None]
        model=JointBrickUNet(4,1,0)
        pred=model(batch['input']);self.assertEqual(pred['joint_logits'].shape,(1,85,20,20,20))
        self.assertFalse(hasattr(model,'anchor_head'));self.assertFalse(hasattr(model,'type_head'))
        labels=pred['joint_logits'].argmax(1)[0].detach().numpy();typ,off=decode_joint(labels)
        np.testing.assert_array_equal(typ,pred['brick_type'].argmax(1)[0].numpy())
        np.testing.assert_array_equal(off,pred['anchor_offset'][0].numpy())
        losses=JointVoxelLoss(.1,1.,.2)(pred,batch)
        torch.testing.assert_close(losses['total'],.1*losses['occupancy']+losses['joint']+.2*losses['type_aux'])
        losses['total'].backward()
        self.assertGreater(float(model.joint_head[-1].weight.grad.abs().sum()),0)
        model.eval()
        with torch.no_grad():self.assertEqual(model(torch.zeros(1,1,32,32,32))['joint_logits'].shape,(1,85,32,32,32))
    def test_uniform_joint_loss_and_ignored_background(self):
        import math
        import torch
        from brickbybrick.joint.losses import JointVoxelLoss
        logits=torch.zeros(1,85,2,2,2,requires_grad=True)
        target=torch.full((1,2,2,2),-100,dtype=torch.long);target[0,0,0,0]=0
        b=dict(valid_mask=target!=-100,joint_class=target,brick_type=target.clone(),occupancy=(target!=-100).float()[:,None])
        pred=dict(joint_logits=logits,occupancy=torch.zeros(1,1,2,2,2,requires_grad=True))
        loss=JointVoxelLoss()(pred,b)
        self.assertAlmostEqual(float(loss['joint']),math.log(85),places=5)
        loss['total'].backward()
        self.assertEqual(float(logits.grad[:,:,1,1,1].abs().sum()),0.)
    def test_joint_dataset_on_original_files(self):
        import torch
        from brickbybrick.joint.dataset import make_loader
        root=Path(__file__).resolve().parents[1]/'examples/synthetic_prepared'
        batch=next(iter(make_loader(root,batch_size=2)))
        self.assertEqual(batch['joint_class'].dtype,torch.int64)
        self.assertEqual(batch['joint_class'].shape,(2,20,20,20))

if __name__=='__main__':unittest.main()

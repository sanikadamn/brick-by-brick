"""Requires real PyTorch. Run on AWS before a full experiment; never silently skip."""
import unittest
import numpy as np
import torch
from brickbybrick.core import encode
from brickbybrick.detr.model import BrickDETR
from brickbybrick.detr.losses import BrickSetLoss, box_masks, expected_boxes
from brickbybrick.detr.dataset import make_loader
from brickbybrick.detr.geometry import target_from_arrays
from brickbybrick.detr.runtime import evaluate_loader


def sample(bricks):
    if bricks:
        data=encode(bricks)
    else:
        data=dict(occupancy=np.zeros((1,20,20,20),dtype=np.float32),bricks=np.empty((0,5),dtype=np.int64))
    b,t,a=target_from_arrays(data)
    return dict(types=torch.from_numpy(t),anchors=torch.from_numpy(a),bricks=torch.from_numpy(b))


class DetrTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_forward_backward_and_empty_target(self):
        torch.manual_seed(1)
        model=BrickDETR(num_queries=4,base_channels=4,hidden_dim=16,heads=2,decoder_layers=2,blocks_per_stage=1,dropout=0)
        x=torch.zeros(2,1,20,20,20);x[0,0,0,:2,:2]=1
        batch=dict(input=x,occupancy=x[:,0],targets=[sample([(2,2,0,0,0)]),sample([])])
        pred=model(x)
        self.assertEqual(pred['type_logits'].shape,(2,4,15))
        self.assertEqual(pred['anchor_logits'].shape,(2,4,3,20))
        criterion=BrickSetLoss(overlap_weight=.01,coverage_weight=.01)
        losses=criterion(pred,batch)
        self.assertTrue(all(torch.isfinite(v).item() for v in losses.values()))
        losses['total'].backward()
        for layer in [model.class_head,model.anchor_head[-1],model.backbone[0][0].body[0]]:
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(float(layer.weight.grad.abs().sum()),0)

    def test_target_permutation_invariance(self):
        torch.manual_seed(5)
        pred=dict(type_logits=torch.randn(1,4,15),anchor_logits=torch.randn(1,4,3,20))
        target=sample([(1,1,0,0,0),(2,2,4,5,1)])
        batch=dict(targets=[target],occupancy=torch.zeros(1,20,20,20))
        criterion=BrickSetLoss()
        a=criterion(pred,batch)
        batch['targets']=[{k:v.flip(0) for k,v in target.items()}]
        b=criterion(pred,batch)
        for key in a:torch.testing.assert_close(a[key],b[key],atol=1e-5,rtol=1e-5)

    def test_soft_box_overlap_identity(self):
        anchor=torch.tensor([[1.,2.,0.],[1.,2.,0.]])
        sizes=torch.tensor([[2.,2.,1.],[2.,2.,1.]])
        masks=box_masks(anchor,sizes)
        pair=.5*(masks.sum(0).square()-masks.square().sum(0))
        torch.testing.assert_close(pair,masks[0]*masks[1],atol=1e-6,rtol=1e-5)

    def test_empty_batch_target_loss(self):
        pred=dict(type_logits=torch.randn(1,4,15,requires_grad=True),anchor_logits=torch.randn(1,4,3,20,requires_grad=True))
        losses=BrickSetLoss()(pred,dict(targets=[sample([])],occupancy=torch.zeros(1,20,20,20)))
        self.assertEqual(float(losses['anchor']),0)
        self.assertEqual(float(losses['geometry']),0)
        losses['total'].backward()
        self.assertTrue(torch.isfinite(pred['type_logits'].grad).all())

    def test_loader_evaluation_and_query_capacity(self):
        loader=make_loader('examples/synthetic_prepared','val',64,batch_size=2,workers=0)
        model=BrickDETR(num_queries=64,base_channels=4,hidden_dim=16,heads=2,decoder_layers=1,blocks_per_stage=1)
        result=evaluate_loader(model,loader,BrickSetLoss(),torch.device('cpu'),max_batches=1)
        self.assertGreater(result['samples'],0)
        self.assertTrue(np.isfinite(result['loss_total']))
        with self.assertRaises(ValueError):
            make_loader('examples/synthetic_prepared','train',0,workers=0)


if __name__=='__main__':unittest.main()

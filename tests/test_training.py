import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
HAS_TORCH=importlib.util.find_spec('torch') is not None
if HAS_TORCH:
    import torch
    from brickbybrick.common.backbone import BrickUNet
    from brickbybrick.voxel.losses import WeightedVoxelLoss
    from brickbybrick.common.metrics import VoxelMetrics
    from brickbybrick.common.dataset import offsets_to_absolute
    from brickbybrick.core import encode
    from brickbybrick.common.training_utils import save_checkpoint,ExperimentLogger


@unittest.skipUnless(HAS_TORCH,'PyTorch not installed')
class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(4)

    def batch(self):
        d=encode([(2,4,3,5,0),(2,4,3,5,1)])
        b={k:torch.from_numpy(d[k].copy())[None] for k in
           ['input','occupancy','brick_type','anchor_xyz','anchor_offset','valid_mask']}
        for k in ('input','occupancy','anchor_xyz','anchor_offset'):b[k]=b[k].float()
        b['brick_type']=b['brick_type'].long();b['structure_id']=['unit']
        return b

    def prediction(self,b):
        shape=b['input'].shape
        return dict(occupancy=torch.randn(shape,requires_grad=True),
            brick_type=torch.randn(shape[0],14,*shape[2:],requires_grad=True),
            anchor_offset=torch.randn(shape[0],3,*shape[2:],requires_grad=True))

    def test_unet_native_and_padded_shapes(self):
        m=BrickUNet(base_channels=4,blocks_per_stage=1,dropout=0)
        for g in (20,32):
            with self.subTest(grid=g),torch.no_grad():
                o=m(torch.randn(1,1,g,g,g))
                self.assertEqual(o['occupancy'].shape,(1,1,g,g,g))
                self.assertEqual(o['brick_type'].shape,(1,14,g,g,g))
                self.assertEqual(o['anchor_offset'].shape,(1,3,g,g,g))

    def test_weighted_sum(self):
        b=self.batch();p=self.prediction(b)
        l=WeightedVoxelLoss(.2,2.,3.)(p,b)
        torch.testing.assert_close(l['total'],.2*l['occupancy']+2*l['brick_type']+3*l['anchor_offset'])

    def test_losses_against_known_values(self):
        import math
        b=self.batch();p=self.prediction(b)
        p['occupancy']=torch.zeros_like(p['occupancy'])
        p['brick_type']=torch.zeros_like(p['brick_type'])
        p['anchor_offset']=b['anchor_offset']+1
        l=WeightedVoxelLoss()(p,b)
        self.assertAlmostEqual(float(l['occupancy']),math.log(2),places=5)
        self.assertAlmostEqual(float(l['brick_type']),math.log(14),places=5)
        self.assertAlmostEqual(float(l['anchor_offset']),.5,places=5)

    def test_default_parameter_count(self):
        m=BrickUNet()
        self.assertEqual(sum(p.numel() for p in m.parameters()),26753490)

    def test_masked_gradients_and_disabled_head(self):
        b=self.batch();p=self.prediction(b)
        loss=WeightedVoxelLoss(0,1,1)(p,b)['total'];loss.backward()
        self.assertEqual(float(p['occupancy'].grad.abs().sum()),0.)
        bg=~b['valid_mask']
        self.assertEqual(float(p['brick_type'].grad.permute(0,2,3,4,1)[bg].abs().sum()),0.)
        self.assertEqual(float(p['anchor_offset'].grad.permute(0,2,3,4,1)[bg].abs().sum()),0.)
        self.assertGreater(float(p['anchor_offset'].grad.abs().sum()),0.)

    def test_empty_foreground_has_finite_loss(self):
        b=self.batch();b['valid_mask'].zero_();b['occupancy'].zero_();b['brick_type'].fill_(-100)
        l=WeightedVoxelLoss()(self.prediction(b),b)
        self.assertEqual(float(l['brick_type']),0.);self.assertEqual(float(l['anchor_offset']),0.)
        self.assertTrue(torch.isfinite(l['total']))

    def test_reject_bad_weights(self):
        for w in ((0,0,0),(-1,1,1),(float('nan'),1,1),(float('inf'),1,1)):
            with self.subTest(weights=w),self.assertRaises(ValueError):WeightedVoxelLoss(*w)

    def test_perfect_metrics_and_anchor_coordinates(self):
        b=self.batch();p=self.prediction(b)
        p['occupancy']=b['occupancy']*40-20
        p['anchor_offset']=b['anchor_offset'].clone()
        p['brick_type']=torch.zeros_like(p['brick_type']).scatter_(1,b['brick_type'].clamp_min(0)[:,None],10.)
        meter=VoxelMetrics();meter.update(p,b);r=meter.compute()
        for k in ('occupancy_iou','type_accuracy_fg','anchor_rounded_accuracy_fg','joint_accuracy_fg','exact_reference_fraction'):
            self.assertEqual(r[k],1.)
        self.assertEqual(r['anchor_mae_xyz_fg'],0.)
        absolute=offsets_to_absolute(p['anchor_offset'])
        mask=b['valid_mask'][:,None].expand_as(absolute)
        torch.testing.assert_close(absolute[mask],b['anchor_xyz'][mask])

    def test_xy_error_not_diluted_by_trivial_z(self):
        b=self.batch();p=self.prediction(b)
        p['anchor_offset']=b['anchor_offset'].clone();p['anchor_offset'][:,:2]+=1
        meter=VoxelMetrics();meter.update(p,b);r=meter.compute()
        self.assertEqual(r['anchor_mae_xy_fg'],1.)
        self.assertAlmostEqual(r['anchor_mae_xyz_fg'],2/3)

    def test_model_optimizer_checkpoint_roundtrip(self):
        b=self.batch();m=BrickUNet(4,1,0);opt=torch.optim.AdamW(m.parameters(),lr=.001)
        criterion=WeightedVoxelLoss()
        criterion(m(b['input']),b)['total'].backward();opt.step();opt.zero_grad()
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'last.pt'
            save_checkpoint(path,{'model':m.state_dict(),'optimizer':opt.state_dict()})
            restored=torch.load(path,weights_only=False)
            n=BrickUNet(4,1,0);n.load_state_dict(restored['model'])
            opt2=torch.optim.AdamW(n.parameters(),lr=.001);opt2.load_state_dict(restored['optimizer'])
            for net,optimizer in ((m,opt),(n,opt2)):
                criterion(net(b['input']),b)['total'].backward();optimizer.step()
            for a,c in zip(m.parameters(),n.parameters()):torch.testing.assert_close(a,c)

    def test_gradients_reach_encoder_and_all_heads(self):
        b=self.batch();m=BrickUNet(4,1,0)
        WeightedVoxelLoss()(m(b['input']),b)['total'].backward()
        for module in (m.encoders[0],m.occupancy_head,m.type_head,m.anchor_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0.)

    def test_wandb_online_resume_arguments(self):
        from unittest.mock import MagicMock
        fake=MagicMock();fake.init.return_value.id='existing'
        cfg=dict(wandb_mode='online',wandb_project='test',wandb_entity=None,run_name='test')
        with patch.dict('sys.modules',{'wandb':fake}):
            logger=ExperimentLogger(cfg,Path('.'),resume_id='existing')
            self.assertEqual(fake.init.call_args.kwargs['resume'],'allow')
            self.assertEqual(fake.init.call_args.kwargs['id'],'existing')
            logger.log({'val/loss_total':1.});logger.finish()
            fake.init.return_value.log.assert_called_once()

    def test_offline_does_not_claim_remote_resume(self):
        from unittest.mock import MagicMock
        fake=MagicMock()
        cfg=dict(wandb_mode='offline',wandb_project='test',wandb_entity=None,run_name='test')
        with patch.dict('sys.modules',{'wandb':fake}):
            ExperimentLogger(cfg,Path('.'),resume_id='old')
            self.assertNotIn('resume',fake.init.call_args.kwargs)
            self.assertNotIn('id',fake.init.call_args.kwargs)


if __name__=='__main__':unittest.main()

import common
import torch,unittest
from model import Fusion
from joint_model import JointFusion
from train import batches
class Tests(unittest.TestCase):
 def base(self):
  torch.manual_seed(23);return Fusion({a+b:([0.] if b=='_mean' else [1.])*n for a,n in [('pair',18),('query',9)] for b in ['_mean','_std']})
 def test_joint_gradient_reaches_every_head(self):
  base=self.base();m=JointFusion(base,torch.tensor([.2,-.3]),torch.tensor(-.2),True);p=torch.rand(4,3,18);q=torch.rand(4,9);s,n=m(p,q);(s.sum()-n.sum()).backward()
  for head in [base.motion,base.appearance,base.gate,base.no_match]:self.assertGreater(float(sum(v.grad.square().sum() for v in head.parameters()).sqrt()),0)
  self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),599)
 def test_control_freezes_heads_but_calibration_learns(self):
  m=JointFusion(self.base(),torch.tensor([.2,-.3]),torch.tensor(-.2),False);p=torch.rand(4,3,18);q=torch.rand(4,9);s,n=m(p,q);(s.sum()-n.sum()).backward();self.assertTrue(all(p.grad is None for p in m.base.parameters()));self.assertIsNotNone(m.log_temperature.grad);self.assertIsNotNone(m.bias.grad);self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),3)
 def test_paired_balanced_orders(self):
  y=torch.tensor([[1],[-0],[1],[0]]);a=batches(y,55,8);b=batches(y,55,8)
  for aa,bb in zip(a,b):self.assertTrue(torch.equal(aa,bb));self.assertEqual(int((y[aa]==1).any(1).sum()),64)
if __name__=='__main__':unittest.main()

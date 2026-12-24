import common as c
import torch,unittest
from model import Fusion
from calibration import Calibrated
class Tests(unittest.TestCase):
 def base(self):return Fusion({a+b:([0.] if b=='_mean' else [1.])*n for a,n in [('pair',18),('query',9)] for b in ['_mean','_std']})
 def test_identity_and_gradient_isolation(self):
  torch.manual_seed(7);base=self.base();m=Calibrated(base,'separate');p=torch.rand(3,4,18);q=torch.rand(3,9);s,n=m(p,q);a,b=base(p,q);self.assertTrue(torch.equal(s,a));self.assertTrue(torch.equal(n,b));(s.sum()).backward();self.assertGreater(float(m.log_temperature.grad.norm()),0);self.assertGreater(float(m.bias.grad.abs()),0);self.assertTrue(all(v.grad is None for v in base.parameters()))
 def test_shared_vs_separate_and_bounds(self):
  m=Calibrated(self.base(),'shared');self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),2);m.log_temperature.data.fill_(100);m.bias.data.fill_(-100);m.project();t,a=m.temperatures();self.assertTrue(torch.equal(t,a));self.assertAlmostEqual(float(t.detach()),10,places=4);self.assertEqual(float(m.bias.detach()),-5)
 def test_decomposition_known_numbers(self):
  m=Calibrated(self.base(),'separate');motion=torch.tensor([21.89538]);app=torch.tensor([-5.261127]);alpha=torch.tensor([.25688693]);reward=m.combine(motion,app,alpha)-torch.tensor([-.3316687]);self.assertAlmostEqual(float(reward.detach()),2.04669,places=4)
  m.log_temperature.data[0]=torch.log(torch.tensor(2.));self.assertLess(float((m.combine(motion,app,alpha)-torch.tensor([-.3316687])).detach()),0)
if __name__=='__main__':unittest.main()

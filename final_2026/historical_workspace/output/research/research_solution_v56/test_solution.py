import common as c
import unittest,torch
from network import RankMLP
from solution_model import BoundedResidual
class Tests(unittest.TestCase):
 def base(self):return RankMLP({a+b:([0.] if b=='_mean' else [1.])*n for a,n in [('pair',18),('query',9)] for b in ['_mean','_std']})
 def test_zero_initial_exact_policy(self):
  torch.manual_seed(9);b=self.base();m=BoundedResidual(b);p=torch.rand(2,4,18);q=torch.rand(2,9);a,n=m(p,q);aa,nn=b(p,q);self.assertTrue(torch.equal(a,aa));self.assertTrue(torch.equal(n,nn));self.assertEqual(sum(v.numel() for v in m.parameters() if v.requires_grad),554)
 def test_bound_and_frozen_teacher(self):
  m=BoundedResidual(self.base());m.correction[-1].bias.data.fill_(100);m.gate[-1].bias.data.fill_(100);p=torch.rand(3,4,18);q=torch.rand(3,9);_,_,d=m(p,q,True);self.assertTrue((d.abs()<=.25).all());self.assertTrue(all(not p.requires_grad for p in m.base.parameters()))
 def test_gradient_only_new_head(self):
  m=BoundedResidual(self.base());p=torch.rand(3,4,18);q=torch.rand(3,9);a,b=m(p,q);a.sum().backward();self.assertIsNotNone(m.correction[-1].weight.grad);self.assertGreater(float(m.correction[-1].weight.grad.norm()),0);self.assertTrue(all(v.grad is None for v in m.base.parameters()))
if __name__=='__main__':unittest.main()

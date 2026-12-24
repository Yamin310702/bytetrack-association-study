import common
import unittest,numpy as np,torch
from model import Fusion,scorer
class Tests(unittest.TestCase):
 def test_fusion_scoring_and_backprop(self):
  torch.manual_seed(7);s={a+b:([0.] if b=='_mean' else [1.])*n for a,n in [('pair',18),('query',9)] for b in ['_mean','_std']};m=Fusion(s)
  p=torch.rand(4,3,18);q=torch.rand(4,9);score,no,alpha,mot,app=m(p,q,True);self.assertTrue(torch.allclose(alpha,torch.full_like(alpha,.5)));self.assertTrue(torch.allclose(score,.5*mot+.5*app));score.sum().backward();self.assertGreater(float(m.gate[-1].weight.grad.abs().sum()),0)
  a,b=scorer(m)(p.numpy(),q.numpy());np.testing.assert_allclose(np.log(np.maximum(p.numpy()[...,0],1e-8)/.8)+a-b[:,None],(score-no[:,None]).detach().numpy(),atol=1e-6)
 def test_alpha_bounds_and_fixed_control(self):
  s={a+b:([0.] if b=='_mean' else [1.])*n for a,n in [('pair',18),('query',9)] for b in ['_mean','_std']};m=Fusion(s,False);self.assertFalse(any(v.requires_grad for v in m.gate.parameters()));p=torch.ones(2,3,18);q=torch.ones(2,9);a=m(p,q,True)[2];self.assertTrue(((a>=0)&(a<=1)).all());self.assertTrue(torch.isfinite(m(p,q)[0]).all())
if __name__=='__main__':unittest.main()

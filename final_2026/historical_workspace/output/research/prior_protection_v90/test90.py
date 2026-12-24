"""Numerical safety/property checks for the proposed deployable bound."""
import common90 as c
import torch,numpy as np
from net90 import bounded_increment
def main():
 rng=np.random.default_rng(20261216);prior=np.r_[0.,np.geomspace(1e-12,1e3,200),-np.geomspace(1e-12,1e3,200),rng.normal(size=10000)];raw=rng.normal(0,1e4,len(prior));S=.31
 for k in [0.,.25,.5,.75]:
  inc=bounded_increment(prior,raw,S,k);after=prior+inc;assert np.array_equal(np.sign(after),np.sign(prior));assert np.all(abs(inc)<=k*np.minimum(abs(prior),S)+1e-15);tt=bounded_increment(torch.tensor(prior),torch.tensor(raw),S,k);assert np.allclose(tt.numpy(),inc,rtol=1e-12,atol=1e-15)
 z=torch.tensor([0.,-1.,1.],requires_grad=True);b=torch.tensor([1.,1.,-1.]);protect=torch.tensor([True,False,False]);loss=torch.relu(b-z)[protect].square().mean();loss.backward();assert z.grad[0]<0 and z.grad[1]==0 and z.grad[2]==0
 c.save(c.OUT/'logic_tests.json',dict(sign_preserved_float64_cases=len(prior)*4,torch_numpy_agree=True,kappa_zero_is_identity=True,protection_gradient_only_verified_mask=True,sign_safety_is_not_assignment_safety=True));print('V90 BOUND / LOSS PROPERTIES PASSED')
if __name__=='__main__':main()

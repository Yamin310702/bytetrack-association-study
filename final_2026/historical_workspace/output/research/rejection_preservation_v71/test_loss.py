import common as c
import torch
from losses import rejection_hinge
def main():
 t=torch.tensor([[-.4,-.3,-.2]]);s=torch.tensor([[.2,.1,.8]],requires_grad=True);known=torch.tensor([[True,False,False]]);unknown=torch.tensor([[False,True,False]]);loss=rejection_hinge(s,t,known,unknown);loss.backward();assert s.grad[0,0]>0 and s.grad[0,1]>0 and s.grad[0,2]==0
 stronger=torch.tensor([[-.8,-.9,9.]],requires_grad=True);zero=rejection_hinge(stronger,t,known,unknown);assert zero==0;zero.backward();assert (stronger.grad==0).all()
 near=torch.tensor([[0.]],requires_grad=True);r=rejection_hinge(near,torch.tensor([[-.001]]),torch.tensor([[True]]),torch.tensor([[False]]));r.backward();assert near.grad>0
 c.save(c.OUT/'loss_tests.json',dict(known_negative_upward_gradient=True,unknown_is_distillation_only=True,positive_exempt_zero_gradient=True,stronger_rejection_unpenalized=True,near_zero_margin_preserved=True));print('REJECTION LOSS TESTS PASSED')
if __name__=='__main__':main()

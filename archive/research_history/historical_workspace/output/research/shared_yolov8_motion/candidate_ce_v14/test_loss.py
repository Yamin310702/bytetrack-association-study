import ce_config as q
import torch,numpy as np
from ce_network import Matcher,categorical_loss,entropy

def main():
    x=torch.tensor([2.,1.,0.],requires_grad=True);y=torch.tensor([True,False,False]);loss=categorical_loss(x,y);expected=-torch.log(x.softmax(0)[0]);torch.testing.assert_close(loss,expected);loss.backward();assert x.grad[0]<0 and (x.grad[1:]>0).all()
    x=torch.tensor([0.,0.,3.],requires_grad=True);loss=categorical_loss(x,torch.tensor([False,False,True]));loss.backward();assert x.grad[-1]<0
    multi=categorical_loss(torch.tensor([1.,1.,0.]),torch.tensor([True,True,False]));assert multi<categorical_loss(torch.tensor([1.,1.,0.]),torch.tensor([True,False,False]))
    assert entropy(torch.tensor([10.,0.]))<entropy(torch.zeros(2))
    m=Matcher();p=torch.randn(3,136);query=torch.randn(8);base=torch.tensor([1.,2.,3.]);logits=m(p,query,base);torch.testing.assert_close(logits,torch.tensor([1.,2.,3.,0.]),atol=0,rtol=0)
    q.save(q.OUT/'loss_tests.json',dict(CE_matches_negative_log_probability=True,correct_candidate_gradient_direction=True,no_match_gradient_direction=True,multiple_positive_target_set=True,entropy_separate_from_correctness=True,zero_initial_residual_exact=True,parameters=sum(p.numel() for p in m.parameters())))
    print('LOSS TESTS PASS')
if __name__=='__main__':main()

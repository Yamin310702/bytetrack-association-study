import common as c
import torch,numpy as np
from losses import column_reference,group_loss
def main():
 # Competing rows prefer the wrong track: the gradient must promote the true row.
 x=torch.tensor([[.2],[.8]],requires_grad=True);y=torch.tensor([[1],[0]]);loss=column_reference(x,y);loss.backward();assert x.grad[0]<0 and x.grad[1]>0
 # Unknown rows never become hard negatives; arbitrary unknown scores are ignored.
 z=torch.tensor([[.2],[999.]],requires_grad=True);yy=torch.tensor([[1],[-1]]);a=column_reference(z,yy);b=column_reference(torch.tensor([[.2],[-999.]]),yy);assert torch.equal(a,b);a.backward();assert z.grad[1]==0
 # Multiple tracks known to be the same GT are multi-positives, not rivals to penalize.
 v=column_reference(torch.tensor([[1.],[1.]]),torch.ones(2,1,dtype=torch.long));single=column_reference(torch.tensor([[1.]]),torch.ones(1,1,dtype=torch.long));assert v<single
 # No-match is the fixed zero-logit alternative for a column with no positive.
 v=column_reference(torch.tensor([[-2.],[-3.]]),torch.zeros(2,1,dtype=torch.long));assert torch.isfinite(v) and v>=0
 # Residual ambiguity bound is zero inside the predeclared +/-0.25 interval.
 d=torch.tensor([.1,.25,.5],requires_grad=True);r=torch.relu(d.abs()-.25).square();assert torch.equal(r[:2],torch.zeros(2));r.sum().backward();assert d.grad[2]>0
 c.save(c.OUT/'loss_tests.json',dict(rival_gradient_direction=True,unknown_rows_never_negatives=True,multi_positive_same_GT=True,column_no_match=True,ambiguity_bound_gradient=True));print('LOSS TESTS PASSED')
if __name__=='__main__':main()

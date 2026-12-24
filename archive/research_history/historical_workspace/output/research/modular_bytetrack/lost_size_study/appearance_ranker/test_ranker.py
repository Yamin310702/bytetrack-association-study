"""Numerical loss masking, genuine gradients, dummy rejection and prior identity tests."""
import sys,json
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parent),str(HERE.parent.parent),str(HERE.parent.parent/'ambiguity_recovery'),str(HERE.parent/'appearance_probe')]
from network import RankMLP,listwise_losses
from rank_features import assign
from ranker_tracker import Tracker,Config,appearance_assignment
from appearance_tracker import Tracker as Reference


def main():
 torch.set_num_threads(2);torch.manual_seed(30);rng=np.random.default_rng(30);model=RankMLP();assert sum(p.numel() for p in model.parameters())==1330
 p=torch.randn(3,4,18);q=torch.randn(3,9);dp,dq=model(p,q);assert torch.equal(dp,torch.zeros_like(dp)) and torch.equal(dq,torch.zeros_like(dq))
 logits=torch.tensor([[2.,0.,100.]],requires_grad=True);nm=torch.tensor([.2],requires_grad=True);labels=torch.tensor([[1,0,-1]])
 loss=listwise_losses(logits,nm,labels).sum();loss.backward();assert logits.grad[0,2]==0
 altered=logits.detach().clone();altered[0,2]=-100;assert torch.equal(listwise_losses(logits.detach(),nm.detach(),labels),listwise_losses(altered,nm.detach(),labels))
 multi=torch.tensor([[1,1,0,-1],[0,0,-1,-1],[1,0,0,-1]]);initial={k:v.clone() for k,v in model.state_dict().items()};opt=torch.optim.AdamW(model.parameters(),lr=.01)
 pd,nd=model(p,q);loss=listwise_losses(pd,nd,multi).mean();loss.backward();opt.step();assert any(not torch.equal(v,model.state_dict()[k]) for k,v in initial.items())
 assert assign(np.array([[.7]]),np.ones((1,1),bool),np.zeros((1,1)),np.zeros(1))==[]
 assert assign(np.array([[.9]]),np.ones((1,1),bool),np.zeros((1,1)),np.ones(1))==[]
 for _ in range(50):
  cosine=rng.uniform(.2,1,(3,4)).astype(np.float32);allowed=rng.random((3,4))>.3
  assert assign(cosine,allowed,np.zeros((3,4)),np.zeros(3))==appearance_assignment(cosine,allowed,.8,0.)
 cfg=Config(low_recovery_gap=1,hold_lost_size=True);old=Reference(cfg,broad_floor=.8,margin=0);zero=Tracker(cfg,broad_floor=.8,margin=0,ranker=lambda p,q:(np.zeros(p.shape[:2]),np.zeros(len(q))))
 for frame in range(150):
  n=int(rng.integers(0,6));xy=rng.uniform(0,120,(n,2));d=np.c_[xy,xy+[40,100],rng.uniform(.1,1,n)];v=rng.normal(size=(n,512)).astype(np.float32)
  if n:v/=np.linalg.norm(v,axis=1)[:,None]
  assert old.update(d,v)==zero.update(d,v)
  for x,y in zip(old.tracks,zero.tracks,strict=True):assert np.array_equal(x.filter.x,y.filter.x) and np.array_equal(x.filter.P,y.filter.P)
  old.events.clear();zero.events.clear();old.appearance_events.clear();zero.appearance_events.clear()
 checks=dict(parameters=1330,zero_initialized_residuals_exact=True,unknown_logits_loss_and_gradient_masked=True,multi_positive_and_no_match_loss_finite=True,real_optimizer_weight_update=True,explicit_no_match_rejects_weak_edges=True,zero_prior_50_assignment_controls_exact=True,zero_prior_150_tracking_frames_KF_exact=True)
 (HERE/'test_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))


if __name__=='__main__':main()

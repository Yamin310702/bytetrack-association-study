import common as c
import unittest,numpy as np,torch
from types import SimpleNamespace
from fusion import Fusion
from network import RankMLP,loss_rows
from kalman import KalmanFilter
from selective_gate import expand_gate
from tracker import Tracker
SCALER=dict(pair_mean=[0]*18,pair_std=[1]*18,query_mean=[0]*9,query_std=[1]*9)
class Tests(unittest.TestCase):
 def test_zero_init_exact_and_fixed_adaptive_equal(self):
  torch.manual_seed(4);base=RankMLP(SCALER);p=torch.rand(3,4,18);q=torch.rand(3,9);a=Fusion(base,SCALER,True);b=Fusion(RankMLP(SCALER),SCALER,False);b.base.load_state_dict(base.state_dict());bp,bn=base(p,q)
  for model in [a,b]:
   x,y,details=model(p,q,True);self.assertTrue(torch.equal(x,bp));self.assertTrue(torch.equal(y,bn));self.assertTrue(torch.equal(details['alpha'],torch.full((3,4),.5)))
 def test_backprop_gate_after_heads_move_and_base_frozen(self):
  torch.manual_seed(8);m=Fusion(RankMLP(SCALER),SCALER);opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01);p=torch.rand(8,3,18);p[...,0]=.8;q=torch.rand(8,9);y=torch.tensor([[1,0,0],[0,0,0]]*4);initial={k:v.clone() for k,v in m.base.state_dict().items()};gategrad=0
  for _ in range(3):
   opt.zero_grad();s,n=m(p,q);loss=loss_rows(s,n,y).mean();loss.backward();gategrad=max(gategrad,sum(float(v.grad.abs().sum()) for v in m.gate.parameters()));opt.step()
  self.assertGreater(gategrad,0);self.assertTrue(all(v.grad is None for v in m.base.parameters()));self.assertTrue(all(torch.equal(v,initial[k]) for k,v in m.base.state_dict().items()))
 def fixture(self):
  box=np.array([0.,0.,20.,40.]);t=SimpleNamespace(id=1,last_seen=1,box=box,filter=KalmanFilter(box));v=np.ones((1,512),np.float32)/np.sqrt(512);d=np.array([[0,0,20,40,.3]]);return t,d,v,{1:(v[0],v[0],1)}
 def test_short_gap_does_not_expand(self):
  t,d,v,g=self.fixture();a,stats=expand_gate(np.array([[False]]),[t],[0],d,v,g,6,'selective');self.assertFalse(a.any())
 def test_long_gap_uses_uncertainty_and_appearance(self):
  t,d,v,g=self.fixture();a,_=expand_gate(np.array([[False]]),[t],[0],d,v,g,7,'selective');self.assertTrue(a.any());a,_=expand_gate(np.array([[False]]),[t],[0],d,-v,g,7,'selective');self.assertFalse(a.any())
 def test_original_edges_never_removed(self):
  t,d,v,g=self.fixture();a,_=expand_gate(np.array([[True]]),[t],[0],d,-v,{},7,'selective');self.assertTrue(a.any())
 def test_outside_scope_no_expansion(self):
  t,d,v,g=self.fixture();a,_=expand_gate(np.array([[False]]),[t],[0],d,v,g,18,'selective');self.assertFalse(a.any())
 def test_offmode_matches_original(self):
  old=c.module('v66_original_test',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;fn=lambda p,q:(np.zeros(p.shape[:-1],np.float32),np.zeros(len(q),np.float32));a=Tracker(30,'Learned',fn,max_low_gap=4);b=old(30,'Learned',fn,max_low_gap=4);v=np.ones((1,512),np.float32)/np.sqrt(512)
  for score in [.9,.9,None,.2,None,None,.8]:
   d=np.array([[0,0,20,40,score]]) if score is not None else np.empty((0,5));vv=v if len(d) else np.empty((0,512));self.assertEqual(np.asarray(a.update(d,vv)).tobytes(),np.asarray(b.update(d,vv)).tobytes())
if __name__=='__main__':unittest.main()

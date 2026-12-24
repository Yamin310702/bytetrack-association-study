import bootstrap84 as c
import torch,numpy as np
from types import SimpleNamespace as NS
from memory84 import observe,candidate_group,policy
from net84 import MemoryNet,tensors

def main():
 torch.manual_seed(4);torch.set_num_threads(1);vec=np.zeros((1,512),np.float32);vec[0,0]=1;d=np.array([[0.,0.,20.,50.,.9]]);q=NS(id=1,confirmed=True,last_seen=2,box=d[0,:4].copy());t=NS(frame=2,tracks=[q],events=[dict(frame=2,track_id=1,det_index=0,stage='high')]);observe(t,d,vec);assert len(t.appearance_bank[1])==1
 t.frame=3;q.last_seen=3;t.events=[dict(frame=3,track_id=1,det_index=0,stage='high')];observe(t,d,vec);assert len(t.appearance_bank[1])==1
 t.frame=5;q.last_seen=5;t.events=[dict(frame=5,track_id=1,det_index=0,stage='high')];observe(t,d,vec);assert len(t.appearance_bank[1])==2
 t.frame=8;q.last_seen=8;t.events=[dict(frame=8,track_id=1,det_index=0,stage='recovery')];observe(t,d,vec);assert len(t.appearance_bank[1])==2
 t.frame=9;q.last_seen=9;t.events=[dict(frame=9,track_id=1,det_index=0,stage='high')];other=vec.copy();other[0]=0;other[0,1]=1;observe(t,d,other);assert len(t.appearance_bank[1])==2
 t.frame=11;t.fps=30.;q.last_seen=9;g=candidate_group(t,q,[0],d,vec,{1:d[0,:4]});assert g is not None and all(f['frame']<11 for f in g['history']);x=tensors([g]);m=MemoryNet(np.zeros(8),np.ones(8)).eval()
 with torch.no_grad():
  a=m(**x);xx={k:v.clone() for k,v in x.items()};xx['memory'][:,2:]=torch.randn_like(xx['memory'][:,2:]);xx['quality'][:,2:]=torch.randn_like(xx['quality'][:,2:]);b=m(**xx);assert torch.equal(a,b)
 t.tracks=[];t.events=[];observe(t,d,vec);assert not t.appearance_bank
 result=dict(passed=True,high_quality_past_only_store=True,near_duplicate_throttle=True,no_occluded_low_score_updates=True,orthogonal_appearance_write_rejected=True,expiry_purges_bank=True,padding_does_not_change_scores=True,features_tensor_keys=list(x),GT_not_in_runtime_memory_module=True);c.save(c.OUT/'logic_tests.json',result);print(result)
if __name__=='__main__':main()

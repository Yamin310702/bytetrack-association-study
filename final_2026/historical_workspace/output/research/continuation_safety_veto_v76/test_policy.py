import boot as b
import torch,numpy as np
import policy as q
from model import RecoveryMLP
def main():
 oldpropose,oldchoose=q.propose,q.choose;rr=[dict(track_id=1,det_index=0,features=np.zeros(30,np.float32)),dict(track_id=2,det_index=1,features=np.ones(30,np.float32))];q.propose=lambda *unused:rr;q.choose=lambda *unused,**kw:[(1,0)]
 class Fake(torch.nn.Module):
  def __init__(self,safe,risk):super().__init__();self.z=torch.logit(torch.tensor([[safe,risk]],dtype=torch.float32))
  def forward(self,x):return self.z.repeat(len(x),1)
 args=(None,None,None,None,None,None,None)
 assert q.policy(None,None,Fake(.9,.1))(*args)==[(1,0)]
 assert q.policy(None,None,Fake(.7,.1))(*args)==[]
 assert q.policy(None,None,Fake(.9,.3))(*args)==[]
 q.choose=lambda *unused,**kw:[];assert q.policy(None,None,Fake(.99,.01))(*args)==[]
 q.propose,q.choose=oldpropose,oldchoose;m=RecoveryMLP(np.zeros(30),np.ones(30));assert sum(p.numel() for p in m.parameters())==1554
 with torch.no_grad():s=m(torch.zeros((2,30))).sigmoid();assert (s[:,0]<.8).all() and (s[:,1]>.2).all()
 b.save(b.OUT/'policy_tests.json',dict(veto_can_preserve_original_choice=True,veto_rejects_low_safe=True,veto_rejects_high_risk=True,veto_cannot_create_choice_when_V74_rejects=True,no_fallback_to_second_candidate=True,parameters_1554=True,explicit_epoch0_reject_all=True));print('POLICY TESTS PASSED',flush=True)
if __name__=='__main__':main()

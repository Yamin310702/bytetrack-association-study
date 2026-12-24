import numpy as np,torch
from torch import nn
MOTION=[2,3,4,5,6,7,9,11,12,16,17]
APPEARANCE=[0,1,10,13,14,15]
CONTEXT=[8,9,10,13,14,15,16,17]
class Fusion(nn.Module):
 def __init__(self,scaler,adaptive=True):
  super().__init__();self.adaptive=adaptive
  def head(n,h):return nn.Sequential(nn.Linear(n,h),nn.ReLU(),nn.Linear(h,1))
  self.motion=head(len(MOTION),16);self.appearance=head(len(APPEARANCE),16);self.gate=head(len(CONTEXT),8);self.no_match=head(9,16)
  for h in [self.motion,self.appearance,self.gate,self.no_match]:nn.init.zeros_(h[-1].weight);nn.init.zeros_(h[-1].bias)
  if not adaptive:self.gate.requires_grad_(False)
  for k,v in scaler.items():self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
 def forward(self,p,q,details=False):
  pp=((p-self.pair_mean)/self.pair_std).clamp(-10,10);qq=((q-self.query_mean)/self.query_std).clamp(-10,10)
  threshold=torch.where(p[...,12]>.5,.3,.5)
  motion=torch.log(p[...,2].clamp_min(1e-8)/threshold)+self.motion(pp[...,MOTION]).squeeze(-1)
  app=torch.log(p[...,0].clamp_min(1e-8)/.8)+self.appearance(pp[...,APPEARANCE]).squeeze(-1)
  alpha=torch.sigmoid(self.gate(pp[...,CONTEXT]).squeeze(-1)) if self.adaptive else torch.full_like(app,.5)
  score=alpha*motion+(1-alpha)*app;no=self.no_match(qq).squeeze(-1)
  return (score,no,alpha,motion,app) if details else (score,no)
def scorer(m):
 def predict(p,q):
  with torch.no_grad():s,n=m(torch.from_numpy(p),torch.from_numpy(q));prior=np.log(np.maximum(p[...,0],1e-8)/.8);return s.numpy()-prior,n.numpy()
 return predict
# Tracker adds appearance prior; scorer subtracts it so final reward is fused score - no-match.
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Fusion(d['scaler'],d['adaptive']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

"""V49 head split with zero-initialized residual on a frozen V31 anchor."""
import torch,numpy as np
from torch import nn
from network import load as base_load
MOTION=[2,3,4,5,6,7,9,11,12,16,17];APPEARANCE=[0,1,10,13,14,15];CONTEXT=[8,9,10,13,14,15,16,17]
class Fusion(nn.Module):
 def __init__(self,base,scaler,adaptive=True):
  super().__init__();self.base=base.eval().requires_grad_(False);self.adaptive=adaptive
  def head(n,h):return nn.Sequential(nn.Linear(n,h),nn.ReLU(),nn.Linear(h,1))
  self.motion=head(len(MOTION),16);self.appearance=head(len(APPEARANCE),16);self.gate=head(len(CONTEXT),8);self.no_match=head(9,16)
  for h in [self.motion,self.appearance,self.gate,self.no_match]:nn.init.zeros_(h[-1].weight);nn.init.zeros_(h[-1].bias)
  if not adaptive:self.gate.requires_grad_(False)
  for k,v in scaler.items():self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
 def train(self,mode=True):super().train(mode);self.base.eval();return self
 def forward(self,p,q,details=False):
  bp,bn=self.base(p,q);pp=((p-self.pair_mean)/self.pair_std).clamp(-10,10);qq=((q-self.query_mean)/self.query_std).clamp(-10,10);mo=self.motion(pp[...,MOTION]).squeeze(-1);ap=self.appearance(pp[...,APPEARANCE]).squeeze(-1);alpha=torch.sigmoid(self.gate(pp[...,CONTEXT]).squeeze(-1)) if self.adaptive else torch.full_like(mo,.5);no=self.no_match(qq).squeeze(-1);delta=alpha*mo+(1-alpha)*ap-no[:,None];pair=bp+delta
  return (pair,bn,dict(alpha=alpha,motion=mo,appearance=ap,no_match_delta=no,delta=delta)) if details else (pair,bn)
def scorer(m):
 def predict(p,q):
  with torch.no_grad():a,b=m(torch.from_numpy(p),torch.from_numpy(q));return a.numpy(),b.numpy()
 return predict
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);base,_=base_load(__import__('pathlib').Path(__file__).resolve().parent.parent/'models/rank_base.pt');m=Fusion(base,d['scaler'],d['adaptive']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

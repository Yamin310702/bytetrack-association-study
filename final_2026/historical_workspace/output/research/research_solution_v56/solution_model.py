import torch,numpy as np
from torch import nn
from network import load as rank_load,RankMLP
from model import Fusion
class BoundedResidual(nn.Module):
 def __init__(self,base,bound=.25):
  super().__init__();self.base=base.eval().requires_grad_(False);self.bound=bound;self.correction=nn.Sequential(nn.Linear(27,16),nn.ReLU(),nn.Linear(16,1));self.gate=nn.Sequential(nn.Linear(9,8),nn.ReLU(),nn.Linear(8,1))
  nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias);nn.init.zeros_(self.gate[-1].weight);nn.init.constant_(self.gate[-1].bias,-2.)
 def forward(self,p,q,details=False):
  with torch.no_grad():pair,no=self.base(p,q)
  pp=((p-self.base.pair_mean)/self.base.pair_std).clamp(-10,10);qq=((q-self.base.query_mean)/self.base.query_std).clamp(-10,10);context=qq[:,None,:].expand(*p.shape[:-1],9);gate=torch.sigmoid(self.gate(qq));delta=self.bound*gate*torch.tanh(self.correction(torch.cat([pp,context],-1)).squeeze(-1));return (pair+delta,no,delta) if details else (pair+delta,no)

def predict(m,arm):
 def fn(p,q):
  with torch.no_grad():a,b=m(torch.from_numpy(p),torch.from_numpy(q))
  if arm!='bounded_residual':a=a-torch.log(torch.from_numpy(p)[...,0].clamp_min(1e-8)/.8)
  return a.numpy(),b.numpy()
 return fn

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False)
 if d['arm']=='bounded_residual':m=BoundedResidual(RankMLP(d['scaler']),d['bound'])
 else:m=Fusion(d['scaler'],True)
 m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

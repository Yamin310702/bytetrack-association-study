import torch,numpy as np
from torch import nn
class SafetyMLP(nn.Module):
 def __init__(self,mean,std):
  super().__init__();self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32));self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32));self.net=nn.Sequential(nn.Linear(54,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2));nn.init.zeros_(self.net[-1].weight)
  with torch.no_grad():self.net[-1].bias.copy_(torch.tensor([-4.,0.]))
 def forward(self,x):return self.net(((x-self.mean)/self.std).clamp(-10,10))
def cbce(z,y):
 parts=[nn.functional.binary_cross_entropy_with_logits(z[y==c],y[y==c].to(z.dtype)) for c in [0,1] if (y==c).any()]
 return torch.stack(parts).mean() if parts else z.sum()*0

def losses(z,y):
 safe=cbce(z[:,0],y[:,0]);risk=cbce(z[:,1],y[:,1]);u=z[:,0]-z[:,1];positive=u[y[:,0]==1];negative=u[y[:,1]==1]
 ranking=nn.functional.softplus(1.-positive[:,None]+negative[None,:]).mean() if len(positive) and len(negative) else u.sum()*0
 return safe+.5*risk+.2*ranking,dict(safe_BCE=safe,risk_BCE=risk,ranking=ranking)

def assess(m,x,y):
 m.eval()
 with torch.no_grad():z=m(x);objective,parts=losses(z,y);s=z.sigmoid();a=(s[:,0]>=.8)&(s[:,1]<=.2)
 good=int((a&(y[:,0]==1)).sum());bad=int((a&(y[:,0]==0)).sum());risk=int((a&(y[:,1]==1)).sum())
 return dict(objective=float(objective),**{k:float(v) for k,v in parts.items()},accepted_safe=good,accepted_unsafe=bad,accepted_risk=risk,accepted_unknown=int((a&(y[:,0]<0)).sum()),eligible=good>=1 and bad==0 and risk==0)

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=SafetyMLP(d['mean'],d['std']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

import numpy as np,torch
from torch import nn
class Judge(nn.Module):
 def __init__(self,norm):
  super().__init__();self.pair=nn.Sequential(nn.Linear(38,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,3));self.no=nn.Sequential(nn.Linear(14,8),nn.ReLU(),nn.Linear(8,1))
  for k,v in zip(['pm','ps','qm','qs'],norm):self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
 def forward(self,p,q):
  pp=((p-self.pm)/self.ps).clamp(-8,8);qq=((q-self.qm)/self.qs).clamp(-8,8);logits=self.pair(torch.cat([pp,qq[:,None].expand(-1,p.shape[1],-1)],-1));no=self.no(qq).squeeze(-1);return logits,no
 def evidence(self,p,q):
  z,no=self(p,q);return torch.logsumexp(z[:,:,:2],-1)-z[:,:,2]-no[:,None]
def normalization(rows):
 p=np.concatenate([r['pair'] for r in rows]);q=np.array([r['query'] for r in rows]);return p.mean(0),np.maximum(p.std(0),.05),q.mean(0),np.maximum(q.std(0),.05)
def pack(rows):
 K=max(len(r['pair']) for r in rows);p=np.zeros((len(rows),K,24),np.float32);y=np.full((len(rows),K),-1,np.int64);free=np.zeros_like(y,bool)
 for i,r in enumerate(rows):k=len(r['pair']);p[i,:k]=r['pair'];y[i,:k]=r['labels'];free[i,:k]=r['free']
 return dict(p=torch.tensor(p),q=torch.tensor(np.array([r['query'] for r in rows])),y=torch.tensor(y),free=torch.tensor(free),supervised=torch.tensor([r['supervised'] for r in rows]))
def loss(m,t):
 z,no=m(t['p'],t['q']);y=t['y'];known=y>=0;pos=known&(y<2);neg=y==2;ev=torch.logsumexp(z[:,:,:2],-1)-z[:,:,2];ce=nn.functional.cross_entropy(z.reshape(-1,3),y.clamp_min(0).reshape(-1),reduction='none').reshape_as(y);cls=torch.stack([ce[y==k].mean() for k in range(3) if (y==k).any()]).mean();bc=nn.functional.binary_cross_entropy_with_logits(ev-no[:,None],pos.float(),reduction='none');bce=torch.stack([bc[mask].mean() for mask in [pos,neg] if mask.any()]).mean();scores=torch.cat([ev.masked_fill(~known,-1e4),no[:,None]],1);lp=scores.log_softmax(1);yes=-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1);none=-lp[:,-1];has=pos.any(1);mask=t['supervised'];rparts=[torch.where(has,yes,none)[mask&(has==v)].mean() for v in [True,False] if (mask&(has==v)).any()];row=torch.stack(rparts).mean() if rparts else z.sum()*0;L=cls+.5*bce+.5*row
 return L,dict(total=float(L.detach()),class_CE=float(cls.detach()),same_BCE=float(bce.detach()),row_CE=float(row.detach()))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Judge(d['norm']);m.load_state_dict(d['state_dict']);return m.eval().requires_grad_(False),d

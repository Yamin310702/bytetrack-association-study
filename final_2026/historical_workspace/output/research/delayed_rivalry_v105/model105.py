import numpy as np,torch
from torch import nn
from pending105 import PAIR_NAMES,QUERY_NAMES
class Relink(nn.Module):
 def __init__(self,normal):
  super().__init__();self.candidate=nn.Sequential(nn.Linear(35,16),nn.ReLU(),nn.Linear(16,1));self.no_match=nn.Sequential(nn.Linear(18,8),nn.ReLU(),nn.Linear(8,1))
  for k,v in zip(['pm','ps','qm','qs'],normal):self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
 def forward(self,p,q):return self.candidate(((p-self.pm)/self.ps).clamp(-8,8)).squeeze(-1),self.no_match(((q-self.qm)/self.qs).clamp(-8,8)).squeeze(-1)
def norm(rows):
 p=np.concatenate([r['pair'] for r in rows if len(r['pair'])]);q=np.array([r['query'] for r in rows]);return p.mean(0),np.maximum(p.std(0),.05),q.mean(0),np.maximum(q.std(0),.05)
def pack(rows):
 K=max(1,max(len(r['pair']) for r in rows));pp=np.zeros((len(rows),K,35),np.float32);yy=np.full((len(rows),K),-1,np.int64);al=np.zeros_like(yy,bool);hard=al.copy();pad=al.copy()
 for i,r in enumerate(rows):k=len(r['pair']);pp[i,:k]=r['pair'];yy[i,:k]=r['labels'];al[i,:k]=r['allowed'];hard[i,:k]=r['hard_negative'];pad[i,:k]=True
 return dict(pair=torch.tensor(pp),query=torch.tensor(np.array([r['query'] for r in rows])),labels=torch.tensor(yy),allowed=torch.tensor(al),hard=torch.tensor(hard),pad=torch.tensor(pad),supervised=torch.tensor([r['supervised'] for r in rows]),positive=torch.tensor([r['positive'] for r in rows]))
def packrank(rows):
 return {k:torch.tensor(np.array([r[k] for r in rows]),dtype=torch.float32) for k in ['posp','posq','negp','negq']} if rows else None
def loss(m,t,r=None):
 sc,no=m(t['pair'],t['query']);known=t['allowed']&(t['labels']>=0);pos=known&(t['labels']==1);lp=torch.cat([sc.masked_fill(~known,-1e4),no[:,None]],1).log_softmax(1);p=-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1);n=-lp[:,-1];ce=torch.where(t['positive'],p,n);parts=[]
 for v in [True,False]:
  mask=t['supervised']&(t['positive']==v)
  if mask.any():parts.append(ce[mask].mean())
 query=torch.stack(parts).mean() if parts else sc.sum()*0;parts=[]
 for mask,target in [(t['pad']&(t['labels']==1),1),(t['allowed']&(t['labels']==0),0),(t['pad']&~t['allowed']&(t['labels']==0),0)]:
  if mask.any():b=nn.functional.binary_cross_entropy_with_logits(sc[mask],torch.full_like(sc[mask],float(target)),reduction='none');w=1+t['hard'][mask].float();parts.append((b*w).sum()/w.sum())
 pair=torch.stack(parts).mean() if parts else sc.sum()*0;rank=sc.sum()*0
 if r is not None:
  a,an=m(r['posp'][:,None],r['posq']);b,bn=m(r['negp'][:,None],r['negq']);rank=torch.relu(.5-(a[:,0]-an)+(b[:,0]-bn)).mean()
 L=query+.25*pair+.25*rank;return L,dict(total=float(L.detach()),query=float(query.detach()),pair=float(pair.detach()),rank=float(rank.detach()))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Relink(d['norm']);m.load_state_dict(d['state_dict']);return m.eval().requires_grad_(False),d

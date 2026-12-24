import torch,numpy as np
from torch import nn
from features95 import PAIR_NAMES,QUERY_NAMES
class Relink(nn.Module):
 def __init__(self,pm,ps,qm,qs):
  super().__init__();self.candidate=nn.Sequential(nn.Linear(len(PAIR_NAMES),16),nn.ReLU(),nn.Linear(16,1));self.no_match=nn.Sequential(nn.Linear(len(QUERY_NAMES),8),nn.ReLU(),nn.Linear(8,1));self.register_buffer('pm',torch.tensor(pm,dtype=torch.float32));self.register_buffer('ps',torch.tensor(ps,dtype=torch.float32));self.register_buffer('qm',torch.tensor(qm,dtype=torch.float32));self.register_buffer('qs',torch.tensor(qs,dtype=torch.float32))
 def forward(self,pair,query):return self.candidate(((pair-self.pm)/self.ps).clamp(-8,8)).squeeze(-1),self.no_match(((query-self.qm)/self.qs).clamp(-8,8)).squeeze(-1)
def norm(rows):
 p=np.concatenate([r['pair'] for r in rows if len(r['pair'])]);q=np.array([r['query'] for r in rows]);return p.mean(0),np.maximum(p.std(0),.05),q.mean(0),np.maximum(q.std(0),.05)
def tensors(rows):
 n=len(rows);K=max(1,max(len(r['pair']) for r in rows));pair=np.zeros((n,K,len(PAIR_NAMES)),np.float32);allowed=np.zeros((n,K),bool);labels=np.full((n,K),-1,np.int64);hard=np.zeros((n,K),bool);pad=np.zeros((n,K),bool)
 for i,r in enumerate(rows):k=len(r['pair']);pair[i,:k]=r['pair'];allowed[i,:k]=r['allowed'];labels[i,:k]=r['labels'];hard[i,:k]=r['hard_negative'];pad[i,:k]=True
 return dict(pair=torch.tensor(pair),query=torch.tensor(np.array([r['query'] for r in rows])),allowed=torch.tensor(allowed),labels=torch.tensor(labels),hard=torch.tensor(hard),pad=torch.tensor(pad),supervised=torch.tensor([r['supervised'] for r in rows]),positive=torch.tensor([r['positive'] for r in rows]))
def loss(m,t):
 scores,no=m(t['pair'],t['query']);known=t['allowed']&(t['labels']>=0);pos=known&(t['labels']==1);logits=torch.cat([scores.masked_fill(~known,-1e4),no[:,None]],1);logp=logits.log_softmax(1);p=-torch.logsumexp(logp[:,:-1].masked_fill(~pos,-1e4),1);n=-logp[:,-1];ce=torch.where(t['positive'],p,n);parts=[]
 for ispos in [True,False]:
  mask=t['supervised']&(t['positive']==ispos)
  if mask.any():parts.append(ce[mask].mean())
 query=torch.stack(parts).mean() if parts else scores.sum()*0;parts=[]
 for mask,target in [(t['pad']&(t['labels']==1),1),(t['allowed']&(t['labels']==0),0),(t['pad']&~t['allowed']&(t['labels']==0),0)]:
  if mask.any():
   z=torch.nn.functional.binary_cross_entropy_with_logits(scores[mask],torch.full_like(scores[mask],float(target)),reduction='none');w=1+t['hard'][mask].float();parts.append((z*w).sum()/w.sum())
 pair=torch.stack(parts).mean() if parts else scores.sum()*0;total=query+.25*pair;return total,dict(query=float(query.detach()),pair=float(pair.detach()),total=float(total.detach()))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Relink(*d['norm']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

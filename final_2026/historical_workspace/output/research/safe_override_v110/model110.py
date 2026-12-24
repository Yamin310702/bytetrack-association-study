import torch,numpy as np
from torch import nn
from features110 import PAIR_NAMES,QUERY_NAMES
class Verifier(nn.Module):
 def __init__(self,normal):
  super().__init__();self.candidate=nn.Sequential(nn.Linear(len(PAIR_NAMES),12),nn.ReLU(),nn.Linear(12,1));self.no_match=nn.Sequential(nn.Linear(len(QUERY_NAMES),8),nn.ReLU(),nn.Linear(8,1))
  for k,v in zip(['pm','ps','qm','qs'],normal):self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
 def forward(self,p,q):return self.candidate(((p-self.pm)/self.ps).clamp(-8,8)).squeeze(-1),self.no_match(((q-self.qm)/self.qs).clamp(-8,8)).squeeze(-1)
def norm(rows):
 p=np.concatenate([r['pair'] for r in rows if len(r['pair'])]);q=np.array([r['query'] for r in rows]);return p.mean(0),np.maximum(p.std(0),.05),q.mean(0),np.maximum(q.std(0),.05)
def tensors(rows):
 n=len(rows);K=max(1,max(len(r['pair']) for r in rows));p=np.zeros((n,K,len(PAIR_NAMES)),np.float32);al=np.zeros((n,K),bool);el=al.copy();lab=np.full((n,K),-1,np.int64);weights=np.ones((n,K),np.float32)
 for i,r in enumerate(rows):
  k=len(r['pair']);p[i,:k]=r['pair'];al[i,:k]=r['allowed'];el[i,:k]=r['eligible'];lab[i,:k]=r['labels'];weights[i,:k]=r['weights']
 return dict(pair=torch.tensor(p),query=torch.tensor(np.array([r['query'] for r in rows])),allowed=torch.tensor(al),eligible=torch.tensor(el),labels=torch.tensor(lab),weights=torch.tensor(weights))
def loss(m,t):
 s,n=m(t['pair'],t['query']);adv=s-n[:,None];known=t['eligible']&(t['labels']>=0);pos=known&(t['labels']==1);neg=known&(t['labels']==0);has=pos.any(1);complete=((~t['eligible'])|(t['labels']>=0)).all(1);supervised=t['eligible'].any(1)&(complete|has);logits=torch.cat([adv.masked_fill(~known,-1e4),torch.zeros_like(n[:,None])],1);lp=logits.log_softmax(1);pv=-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1);nv=-lp[:,-1];ce=torch.where(has,pv,nv);parts=[]
 for y in [True,False]:
  mask=supervised&(has==y)
  if mask.any():parts.append(ce[mask].mean())
 query=torch.stack(parts).mean() if parts else adv.sum()*0
 def bce(mask):
  parts=[]
  for y in [0,1]:
   mm=mask&(t['labels']==y)
   if mm.any():v=nn.functional.binary_cross_entropy_with_logits(adv[mm],torch.full_like(adv[mm],float(y)),reduction='none');w=t['weights'][mm];parts.append((v*w).sum()/w.sum())
  return torch.stack(parts).mean() if parts else adv.sum()*0
 main=bce(known);aux=bce(t['allowed']&~t['eligible']&(t['labels']>=0));rr=[]
 for i in range(len(s)):
  pp=adv[i,pos[i]];nnn=adv[i,neg[i]]
  if len(pp) and len(nnn):rr.append(nn.functional.relu(.5-pp[:,None]+nnn[None,:]).mean())
 rank=torch.stack(rr).mean() if rr else adv.sum()*0;total=query+.5*main+.25*aux+.5*rank
 return total,dict(total=float(total.detach()),query=float(query.detach()),override_BCE=float(main.detach()),auxiliary_BCE=float(aux.detach()),ranking=float(rank.detach()))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Verifier(d['norm']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

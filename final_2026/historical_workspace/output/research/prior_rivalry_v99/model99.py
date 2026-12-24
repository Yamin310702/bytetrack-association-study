import torch,numpy as np
from torch import nn
class Residual(nn.Module):
 def __init__(self,norm):
  super().__init__();self.pair=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,1));self.query=nn.Sequential(nn.Linear(14,8),nn.ReLU(),nn.Linear(8,1))
  for h in [self.pair,self.query]:nn.init.zeros_(h[-1].weight);nn.init.zeros_(h[-1].bias)
  for k,v in zip(['pm','ps','qm','qs'],norm):self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
 def forward(self,p,q):return 2*torch.tanh(self.pair(((p-self.pm)/self.ps).clamp(-8,8)).squeeze(-1)-self.query(((q-self.qm)/self.qs).clamp(-8,8)).squeeze(-1)[:,None])
def normalization(rows):
 p=np.concatenate([r['pair'] for r in rows]);q=np.array([r['query'] for r in rows]);return p.mean(0),np.maximum(p.std(0),.05),q.mean(0),np.maximum(q.std(0),.05)
def pack(rows):
 n=len(rows);K=max(len(r['pair']) for r in rows);p=np.zeros((n,K,24),np.float32);q=np.array([r['query'] for r in rows]);teacher=np.zeros((n,K),np.float32);y=np.full((n,K),-1,np.int64);prior=np.zeros((n,K),bool);hard=prior.copy()
 for i,r in enumerate(rows):k=len(r['pair']);p[i,:k]=r['pair'];teacher[i,:k]=r['teacher'];y[i,:k]=r['labels'];prior[i,:k]=r['protected'];hard[i,:k]=r['hard']
 return dict(p=torch.tensor(p),q=torch.tensor(q),teacher=torch.tensor(teacher),y=torch.tensor(y),prior=torch.tensor(prior),hard=torch.tensor(hard),supervised=torch.tensor([r['supervised'] for r in rows]),nomatch=torch.tensor([r['teacher_no_match'] for r in rows]))
def packrank(rows):
 if not rows:return None
 return {k:torch.tensor(np.array([r[k] for r in rows]),dtype=torch.float32) for k in ['posp','posq','posr','negp','negq','negr']}
def mean(x,mask):return x[mask].mean() if mask.any() else x.sum()*0
def loss(m,t,r=None):
 delta=m(t['p'],t['q']);reward=t['teacher']+delta;y=t['y'];known=y>=0;pos=y==1;neg=y==0;logits=torch.cat([reward.masked_fill(~known,-1e4),torch.zeros(len(y),1)],1);logp=logits.log_softmax(1);lp=-torch.logsumexp(logp[:,:-1].masked_fill(~pos,-1e4),1);ln=-logp[:,-1];positive=pos.any(1);parts=[torch.where(positive,lp,ln)[t['supervised']&(positive==v)].mean() for v in [True,False] if (t['supervised']&(positive==v)).any()];row=torch.stack(parts).mean() if parts else delta.sum()*0;bc=nn.functional.binary_cross_entropy_with_logits(reward,y.clamp_min(0).float(),reduction='none');bp=[mean(bc,pos),mean(bc*(1+t['hard'].float()),neg)];bce=sum(bp)/2;protect=mean(nn.functional.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none'),t['prior']);keep=mean(torch.relu(torch.minimum(t['teacher'],torch.full_like(reward,.25))-reward).square(),t['prior']);chosen=reward.masked_fill(~t['prior'],-1e4).max(1).values;rankmask=neg&t['prior'].any(1)[:,None];rank=mean(torch.relu(.25-(chosen[:,None]-reward)),rankmask);rejectmask=neg&t['nomatch'][:,None]&(t['teacher']<=0);reject=mean(torch.relu(reward-torch.minimum(t['teacher'],torch.full_like(reward,-.05))).square(),rejectmask);column=delta.sum()*0
 if r is not None:
  a=r['posr']+m(r['posp'][:,None],r['posq']).squeeze(1);b=r['negr']+m(r['negp'][:,None],r['negq']).squeeze(1);column=torch.relu(.25-a+b).mean()
 total=row+.25*column+.1*bce+2*protect+keep+.5*rank+.5*reject
 return total,dict(total=float(total.detach()),row=float(row.detach()),column=float(column.detach()),prior=float(protect.detach()),prior_rank=float(rank.detach()),reject=float(reject.detach()))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Residual(d['norm']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

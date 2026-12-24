import torch,numpy as np
from torch import nn
from model95 import Relink,norm,tensors,load as load_teacher
class Protected(nn.Module):
 def __init__(self,normal,teacher,bias):
  super().__init__();self.teacher=teacher.requires_grad_(False).eval();self.residual=Relink(*normal);self.bias=float(bias)
  nn.init.zeros_(self.residual.candidate[-1].weight);nn.init.zeros_(self.residual.candidate[-1].bias);nn.init.zeros_(self.residual.no_match[-1].weight);nn.init.zeros_(self.residual.no_match[-1].bias)
 def components(self,p,q):
  # Keep feature derivatives for masking tests; teacher parameters remain frozen.
  s,n=self.teacher(p,q);dp,dn=self.residual(p,q);dp=.5*torch.tanh(dp);dn=.5*torch.tanh(dn)
  return s-self.bias+dp,n+dn,s-self.bias,n,dp,dn
 def forward(self,p,q):return self.components(p,q)[:2]

def loss(m,t):
 s,n,bs,bn,dp,dn=m.components(t['pair'],t['query']);known=t['allowed']&(t['labels']>=0);pos=known&(t['labels']==1);neg=known&(t['labels']==0);adv=s-n[:,None];base=bs-bn[:,None]
 logits=torch.cat([adv.masked_fill(~known,-1e4),torch.zeros_like(n[:,None])],1);lp=logits.log_softmax(1);positive=-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1);negative=-lp[:,-1];ce=torch.where(t['positive'],positive,negative);parts=[]
 for y in [True,False]:
  mask=t['supervised']&(t['positive']==y)
  if mask.any():parts.append(ce[mask].mean())
 query=torch.stack(parts).mean() if parts else adv.sum()*0
 parts=[]
 for mask,y in [(pos,1),(neg,0)]:
  if mask.any():
   v=nn.functional.binary_cross_entropy_with_logits(adv[mask],torch.full_like(adv[mask],float(y)),reduction='none');w=1+t['hard'][mask].float();parts.append((v*w).sum()/w.sum())
 pair=torch.stack(parts).mean() if parts else adv.sum()*0
 ranks=[];protect=[];protected_rows=0
 for i in range(len(s)):
  pp=torch.where(pos[i])[0];nnn=torch.where(neg[i])[0]
  if len(pp) and len(nnn):ranks.append(nn.functional.relu(.5-(adv[i,pp,None]-adv[i,nnn][None,:])).mean())
  eligible=t['allowed'][i]
  if eligible.any():
   winner=bs[i].masked_fill(~eligible,-1e4).argmax()
   if pos[i,winner] and base[i,winner].detach()>0:
    protected_rows+=1;target=base[i,winner].detach().clamp(0,.5);protect.append(nn.functional.relu(target-adv[i,winner]))
    if len(nnn):
     target=(bs[i,winner]-bs[i,nnn]).detach().clamp(0,.5);protect.append(nn.functional.relu(target-(s[i,winner]-s[i,nnn])).mean())
 rank=torch.stack(ranks).mean() if ranks else adv.sum()*0;protection=torch.stack(protect).mean() if protect else adv.sum()*0
 reg=(dp[known].square().mean() if known.any() else adv.sum()*0)+(dn[t['supervised']].square().mean() if t['supervised'].any() else n.sum()*0)
 total=query+.25*pair+.5*rank+protection+.05*reg
 return total,dict(total=float(total.detach()),query=float(query.detach()),pair=float(pair.detach()),ranking=float(rank.detach()),protection=float(protection.detach()),correction_penalty=float(reg.detach()),protected_query_count=protected_rows)

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);teacher,_=load_teacher(d['teacher_path']);m=Protected(d['norm'],teacher,d['teacher_bias']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

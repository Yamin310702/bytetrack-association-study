import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from model95 import load as loadteacher
class MemoryNet(nn.Module):
 def __init__(self,teacher,bias):
  super().__init__();self.teacher=teacher.eval().requires_grad_(False);self.bias=float(bias);self.projection=nn.Linear(512,32,bias=False);self.feature_norm=nn.LayerNorm(32);self.slot=nn.Sequential(nn.Linear(68,16),nn.ReLU(),nn.Linear(16,1));self.candidate=nn.Sequential(nn.Linear(95,32),nn.ReLU(),nn.Linear(32,1));self.no_match=nn.Sequential(nn.Linear(44,16),nn.ReLU(),nn.Linear(16,1));self.identity_aux=nn.Sequential(nn.Linear(66,16),nn.ReLU(),nn.Linear(16,1))
  for head in [self.candidate,self.no_match]:nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
 def train(self,mode=True):super().train(mode);self.teacher.eval();return self
 def read(self,memory,meta,current,mask):
  z=F.normalize(self.feature_norm(self.projection(memory)),dim=-1);cur=F.normalize(self.feature_norm(self.projection(current)),dim=-1);q=F.normalize(cur.mean(1),dim=-1);raw=torch.einsum('nsd,ntd->nst',memory,current);qz=q[:,None,:].expand_as(z);x=torch.cat(((z-qz).abs(),z*qz,meta[...,:1],meta[...,1:2].clamp(0,5)/5,raw),-1);logits=self.slot(x).squeeze(-1);alllog=torch.cat((logits.masked_fill(~mask,-1e4),torch.zeros_like(logits[:,:1])),1);weight=alllog.softmax(1);pooled=(weight[:,:-1,None]*z).sum(1);dot=(pooled*q).sum(1);null=weight[:,-1];identity=self.identity_aux(torch.cat(((pooled-q).abs(),pooled*q,dot[:,None],null[:,None]),1)).squeeze(-1);features=torch.cat(((pooled-q).abs(),pooled*q,dot[:,None],null[:,None],raw.max(-1).values.masked_fill(~mask,-2).max(1).values[:,None],torch.sum(cur[:,0]*cur[:,1],-1)[:,None],mask.sum(1)[:,None]/8),1);return features,identity,alllog,weight
 def components(self,pair,query,memory,meta,current,mask,strength=1.):
  s,n=self.teacher(pair,query);B,K=pair.shape[:2];ready=mask.any(-1);row=ready.any(-1);cur=F.normalize(self.feature_norm(self.projection(current)),dim=-1).mean(1);q=((query-self.teacher.qm)/self.teacher.qs).clamp(-8,8);dn=.5*torch.tanh(self.no_match(torch.cat((q,cur),1)).squeeze(-1))*row;dp=dn[:,None].expand(B,K).clone();aux=None
  if ready.any():
   ii,jj=ready.nonzero(as_tuple=True);feat,ident,slotlog,w=self.read(memory[ii,jj],meta[ii,jj],current[ii],mask[ii,jj]);p=((pair[ii,jj]-self.teacher.pm)/self.teacher.ps).clamp(-8,8);dd=.5*torch.tanh(self.candidate(torch.cat((p,feat),1)).squeeze(-1));dp[ii,jj]=dd;aux=dict(i=ii,j=jj,identity=ident,slotlog=slotlog,weights=w)
  return dict(scores=s+strength*dp,no_match=n+strength*dn,base_scores=s,base_no=n,dp=dp,dn=dn,ready=ready,aux=aux)
 def forward(self,*args,**kw):r=self.components(*args,**kw);return r['scores'],r['no_match']

def slot_loss(logits,labels,mask):
 known=mask&(labels>=0);positive=known&(labels==1);complete=(~mask|known).all(1);has=positive.any(1);supervised=has|complete;ls=logits[:,:-1].masked_fill(~known,-1e4);lp=torch.cat((ls,logits[:,-1:]),1).log_softmax(1);v=torch.where(has,-torch.logsumexp(lp[:,:-1].masked_fill(~positive,-1e4),1),-lp[:,-1]);return v[supervised].mean() if supervised.any() else logits.sum()*0

def natural_loss(m,t):
 r=m.components(t['pair'],t['query'],t['memory'],t['meta'],t['current'],t['mask']);s,n=r['scores'],r['no_match'];known=t['allowed']&(t['labels']>=0);pos=known&(t['labels']==1);neg=known&(t['labels']==0);adv=s-n[:,None]-m.bias;base=r['base_scores']-r['base_no'][:,None]-m.bias;has=pos.any(1);complete=(~t['allowed']|(t['labels']>=0)|~t['pad']).all(1);sup=t['allowed'].any(1)&(has|complete);lp=torch.cat((adv.masked_fill(~known,-1e4),torch.zeros_like(n[:,None])),1).log_softmax(1);v=torch.where(has,-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1),-lp[:,-1]);parts=[v[sup&(has==z)].mean() for z in [True,False] if (sup&(has==z)).any()];ce=torch.stack(parts).mean() if parts else s.sum()*0;parts=[]
 for mask,y in [(pos,1),(neg,0)]:
  if mask.any():parts.append(F.binary_cross_entropy_with_logits(adv[mask],torch.full_like(adv[mask],float(y))))
 bce=torch.stack(parts).mean() if parts else s.sum()*0;rank=[];protect=[]
 for i in range(len(s)):
  pp=torch.where(pos[i])[0];nnn=torch.where(neg[i])[0]
  if len(pp) and len(nnn):rank.append(F.relu(.5-(adv[i,pp,None]-adv[i,nnn][None,:])).mean())
  if known[i].any():
   winner=r['base_scores'][i].masked_fill(~t['allowed'][i],-1e4).argmax()
   if pos[i,winner] and base[i,winner].detach()>0:
    protect.append(F.relu(base[i,winner].detach().clamp(0,.5)-adv[i,winner]))
    if len(nnn):protect.append(F.relu((r['base_scores'][i,winner]-r['base_scores'][i,nnn]).detach().clamp(0,.5)-(s[i,winner]-s[i,nnn])).mean())
 rk=torch.stack(rank).mean() if rank else s.sum()*0;pr=torch.stack(protect).mean() if protect else s.sum()*0;reg=(r['dp'][known].square().mean() if known.any() else s.sum()*0)+(r['dn'][sup].square().mean() if sup.any() else s.sum()*0);sl=s.sum()*0
 if r['aux'] is not None:
  z=r['aux'];sl=slot_loss(z['slotlog'],t['slot_labels'][z['i'],z['j']],t['mask'][z['i'],z['j']])
 total=ce+.25*bce+.5*rk+.5*pr+.05*reg+.5*sl;return total,dict(action_CE=float(ce.detach()),action_BCE=float(bce.detach()),ranking=float(rk.detach()),protection=float(pr.detach()),correction=float(reg.detach()),slot_CE=float(sl.detach()),natural_total=float(total.detach()))

def view_loss(m,t):
 _,identity,logits,_=m.read(t['memory'],t['meta'],t['current'],t['mask']);parts=[]
 for y in [0,1]:
  mask=t['labels']==y
  if mask.any():parts.append(F.binary_cross_entropy_with_logits(identity[mask],torch.full_like(identity[mask],float(y))))
 bce=torch.stack(parts).mean() if parts else identity.sum()*0;sl=slot_loss(logits,t['slot_labels'],t['mask']);loss=.5*bce+.5*sl;return loss,dict(view_identity_BCE=float(bce.detach()),view_slot_CE=float(sl.detach()),view_total=float(loss.detach()))

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);teacher,_=loadteacher(d['teacher_path']);m=MemoryNet(teacher,d['teacher_bias']);missing,unexpected=m.load_state_dict(d['state_dict'],strict=False);assert not unexpected and all(k.startswith('teacher.') for k in missing);m.eval().requires_grad_(False);return m,d

import torch,numpy as np
from torch import nn
from torch.nn import functional as F

def tensors(groups):
 b=len(groups);mem=np.zeros((b,8,512),np.float32);quality=np.zeros((b,8,3),np.float32);mask=np.zeros((b,8),bool);cand=np.zeros((b,8,512),np.float32);geo=np.zeros((b,8,8),np.float32);cm=np.zeros((b,8),bool)
 for i,g in enumerate(groups):
  n=len(g['memory']);c=len(g['candidates']);mem[i,:n]=g['memory'];quality[i,:n]=g['quality'];mask[i,:n]=True;cand[i,:c]=g['candidates'];geo[i,:c]=g['geometry'];cm[i,:c]=True
 return dict(memory=torch.from_numpy(mem),quality=torch.from_numpy(quality),memory_mask=torch.from_numpy(mask),candidates=torch.from_numpy(cand),geometry=torch.from_numpy(geo),candidate_mask=torch.from_numpy(cm))
class MemoryNet(nn.Module):
 def __init__(self,mean,std):
  super().__init__();self.proj=nn.Linear(512,32,bias=False);self.attention=nn.Sequential(nn.Linear(67,16),nn.ReLU(),nn.Linear(16,1,bias=False));self.match=nn.Sequential(nn.Linear(77,32),nn.ReLU(),nn.Linear(32,1));self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32));self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
 def forward(self,memory,quality,memory_mask,candidates,geometry,candidate_mask,mode='memory8'):
  mask=memory_mask.clone()
  if mode=='single':mask[:]=False;mask[torch.arange(len(mask)),memory_mask.sum(1)-1]=True
  m=F.normalize(self.proj(memory),dim=-1);c=F.normalize(self.proj(candidates),dim=-1);a=m[:,None,:,:].expand(-1,c.shape[1],-1,-1);z=c[:,:,None,:].expand(-1,-1,m.shape[1],-1);qq=quality[:,None,:,:].expand(-1,c.shape[1],-1,-1).clone();qq[:,:,:,2]=qq[:,:,:,2].clamp(0,5)/5.;features=torch.cat(((a-z).abs(),a*z,qq),-1);attention=self.attention(features).squeeze(-1).masked_fill(~mask[:,None,:],-1e4).softmax(-1);pooled=(attention[:,:,:,None]*a).sum(2);raw=torch.einsum('bsd,bcd->bcs',memory,candidates);masked=raw.masked_fill(~mask[:,None,:],-2);mx=masked.max(-1).values;avg=(raw*mask[:,None,:]).sum(-1)/mask.sum(-1)[:,None];last=raw.gather(-1,(memory_mask.sum(-1)-1)[:,None,None].expand(-1,c.shape[1],1)).squeeze(-1);dot=(pooled*c).sum(-1);count=(mask.sum(-1).float()/8)[:,None].expand_as(dot);g=((geometry-self.mean)/self.std).clamp(-10,10);x=torch.cat(((pooled-c).abs(),pooled*c,dot[:,:,None],mx[:,:,None],avg[:,:,None],last[:,:,None],count[:,:,None],g),-1);assert x.shape[-1]==77;return self.match(x).squeeze(-1)

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=MemoryNet(d['mean'],d['std']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

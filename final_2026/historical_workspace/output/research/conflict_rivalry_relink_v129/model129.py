import torch,numpy as np
from torch import nn
class Safety(nn.Module):
 def __init__(self,norm):
  super().__init__()
  for k,v in zip(['cm','cs','sm','ss'],norm):self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
  self.source=nn.Sequential(nn.Linear(18,16),nn.ReLU(),nn.Linear(16,8),nn.ReLU());self.conflict=nn.Linear(8,1);self.risk=nn.Sequential(nn.Linear(72,24),nn.ReLU(),nn.Linear(24,1));nn.init.zeros_(self.risk[-1].weight);nn.init.constant_(self.risk[-1].bias,-3.)
 def encode(self,s):return self.source(((s-self.sm)/self.ss).clamp(-8,8))
 def forward(self,x,s):return self.risk(torch.cat([((x-self.cm)/self.cs).clamp(-8,8),self.encode(s)],-1)).squeeze(-1)
 def source_logit(self,s):return self.conflict(self.encode(s)).squeeze(-1)
class Adapter(nn.Module):
 def __init__(self,base,safety,strength):super().__init__();self.base=base;self.safety=safety;self.strength=strength;self.queries=[];self.position=0
 def bind(self,queries):self.queries=queries;self.position=0
 def forward(self,pair,query):
  q=self.queries[self.position];self.position+=1;assert np.array_equal(pair.numpy()[0],q['pair']) and np.array_equal(query.numpy()[0],q['query']);score,no=self.base(pair,query)
  if self.strength==0:return score,no
  logits=self.safety(torch.tensor(q['context'])[None],torch.tensor(q['source'])[None]);return score-4*self.strength*logits.sigmoid(),no
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Safety(d['norm']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

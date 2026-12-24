"""GT-free V129 no-match guard, plus explicitly separate offline interventions."""
import common138 as c
import torch,numpy as np
from torch import nn
class GuardAdapter(nn.Module):
 def __init__(self,base,frozen,bias):super().__init__();self.base=base;self.frozen=frozen;self.bias=bias;self.position=0;self.queries=[];self.events=[]
 def bind(self,queries):self.queries=queries;self.position=0
 def forward(self,pair,query):
  q=self.queries[self.position];self.position+=1;assert np.array_equal(pair.numpy()[0],q['pair']) and np.array_equal(query.numpy()[0],q['query']);score,no=self.base(pair,query);x=torch.tensor(q['context'])[None];s=torch.tensor(q['source'])[None];z=self.frozen.continuity_logit(x,s);person=self.frozen.identity_logit(x);prior_score=score-4*z.sigmoid();fused=score-4*(z-person.tanh()).sigmoid();prior_adv=prior_score-no[:,None]-self.bias;veto=prior_adv<=0;guarded=torch.where(veto,torch.minimum(fused,prior_score),fused)
  for j,cand in enumerate(q['candidates']):
   if cand['allowed']:self.events.append(dict(frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],prior_advantage=float(prior_adv[0,j]),frozen_advantage=float(fused[0,j]-no[0]-self.bias),guard_advantage=float(guarded[0,j]-no[0]-self.bias),veto=bool(veto[0,j]),person_logit=float(person[0,j])))
  return guarded,no
class DiagnosticAdapter(nn.Module):
 def __init__(self,adapter,keys):super().__init__();self.adapter=adapter;self.keys=keys;self.queries=[];self.position=0
 def bind(self,queries):self.queries=queries;self.position=0;self.adapter.bind(queries)
 def forward(self,pair,query):
  q=self.queries[self.position];self.position+=1;score,no=self.adapter(pair,query);score=score.clone()
  for j,cand in enumerate(q['candidates']):
   if (q['frame'],q['new_ID'],cand['old_ID']) in self.keys:score[0,j]=-1e6
  return score,no


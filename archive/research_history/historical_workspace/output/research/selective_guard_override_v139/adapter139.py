import common139 as c
import torch,numpy as np
from torch import nn
from features139 import frame_features
class SelectiveAdapter(nn.Module):
 def __init__(self,base,frozen,bias,head=None,enabled=False):super().__init__();self.base=base;self.frozen=frozen;self.bias=bias;self.head=head;self.enabled=enabled;self.prepared=[];self.position=0;self.events=[]
 def bind_frame(self,fr,aliases):self.prepared=frame_features(fr,self.base,self.frozen,self.bias,aliases);self.position=0
 def forward(self,pair,query):
  r=self.prepared[self.position];self.position+=1;q=r['q'];assert np.array_equal(pair.numpy()[0],q['pair']) and np.array_equal(query.numpy()[0],q['query']);score=r['guard'].clone();prob=np.zeros(len(r['E']),float)
  if self.head is not None:
   with torch.inference_mode():prob=self.head(torch.tensor(r['features'])).sigmoid().numpy()
  scope=r['E']&(r['A0']<=0)&(r['Af']>0);permit=scope&(prob>=.90)&self.enabled
  for j in np.flatnonzero(permit):score[0,j]=r['fused'][0,j]
  for j,cand in enumerate(q['candidates']):
   if cand['allowed']:self.events.append(dict(frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],decoder_eligible=bool(r['E'][j]),actual_override_scope=bool(scope[j]),safe_score=float(prob[j]),permitted=bool(permit[j]),A0=float(r['A0'][j]),Af=float(r['Af'][j]),final_advantage=float(score[0,j]-r['no'][0]-self.bias)))
  return score,r['no']


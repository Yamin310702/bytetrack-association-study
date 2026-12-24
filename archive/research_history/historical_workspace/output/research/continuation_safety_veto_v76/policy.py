import torch,numpy as np
from proposals import propose
from model import choose
def policy(basefn,old,veto=None):
 def call(t,pred,d,v,ut,ud,out):
  rr=propose(t,pred,d,v,ut,ud,out,basefn);pairs=choose(old,rr,anti=True)
  if not pairs or veto is None:return pairs
  tid,k=pairs[0];r=next(r for r in rr if r['track_id']==tid and r['det_index']==k)
  with torch.no_grad():s=veto(torch.tensor(r['features'])[None]).sigmoid()[0]
  return pairs if s[0]>=.8 and s[1]<=.2 else []
 return call

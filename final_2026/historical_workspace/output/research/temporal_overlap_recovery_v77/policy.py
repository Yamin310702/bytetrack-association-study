import torch,numpy as np
from proposals import propose
from model import choose
import context_features as ctx
def policy(basefn,old,veto=None,dimension=30):
 def call(t,pred,d,v,ut,ud,out):
  rr=propose(t,pred,d,v,ut,ud,out,basefn);pairs=choose(old,rr,anti=True)
  if not pairs or veto is None:return pairs
  tid,k=pairs[0];r=next(r for r in rr if r['track_id']==tid and r['det_index']==k);x=r['features'] if dimension==30 else np.r_[r['features'],ctx.make(t,pred,d,v,tid,k)][:dimension].astype(np.float32)
  with torch.no_grad():s=veto(torch.tensor(x)[None]).sigmoid()[0]
  return pairs if s[0]>=.8 and s[1]<=.2 else []
 return call

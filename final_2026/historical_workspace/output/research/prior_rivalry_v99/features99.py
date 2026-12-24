import numpy as np
from features import make,assign
STAGES=['high','low','recovery']
def features(t,stage,pool,indices,overlap,pred,d,v,reward,allowed,stream):
 pf,qf,cos,mask=make(pool,indices,d,v,pred,t.gallery,t.frame,t.fps,overlap,allowed);one=np.eye(3,dtype=np.float32)[STAGES.index(stage)];nr,nc=allowed.shape;p=np.zeros((nr,nc,24),np.float32);q=np.zeros((nr,14),np.float32)
 for i,tr in enumerate(pool):
  hh=stream.hist[tr.id];cons=float(hh[-1]['vector']@hh[-2]['vector']) if len(hh)>=2 else 0.;speed=0.
  if len(hh)>=2:
   wh=np.maximum(hh[-1]['box'][2:]-hh[-1]['box'][:2],1.);c0=(hh[-2]['box'][:2]+hh[-2]['box'][2:])/2;c1=(hh[-1]['box'][:2]+hh[-1]['box'][2:])/2;speed=float(np.linalg.norm((c1-c0)/wh))
  p[i,:,:18]=pf[i];p[i,:,18]=np.clip(reward[i]/8,-8,8);p[i,:,19:22]=one;p[i,:,22]=cons;p[i,:,23]=speed;q[i]=np.r_[qf[i],one,cons,np.log1p(len(hh))]
 return p,q

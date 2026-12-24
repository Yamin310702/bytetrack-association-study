"""GT-free confidence/overlap-aware EMA rate. No new write eligibility."""
import numpy as np

def quality(d):
 d=np.asarray(d,float).reshape(-1,5)
 if not len(d):return np.zeros(0),np.zeros(0)
 b=d[:,:4];wh=np.maximum(b[:,2:]-b[:,:2],0);area=wh.prod(1)
 inter=np.maximum(np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2]),0).prod(2)
 np.fill_diagonal(inter,0);inter[:,d[:,4]<.6]=0
 overlap=(inter/np.maximum(area[:,None],1e-9)).max(1)
 trust=np.clip((d[:,4]-.6)/.4,0,1)
 return trust,overlap

def blend(old,value,beta):
 if beta==0:return old.copy()
 # Preserve original float32 arithmetic exactly in the explicit no-op.
 result=.9*old+.1*value if beta==.1 else (1.-beta)*old+beta*value
 length=np.linalg.norm(result)
 return result/length if length>0 else old.copy()

class Rate:
 def __init__(self,config):self.config=config;self.trust=np.zeros(0);self.overlap=np.zeros(0)
 def prepare(self,d):self.trust,self.overlap=quality(d)
 def beta(self,event):
  k=event['det_index'];mode=self.config['mode']
  if mode=='fixed':return self.config['beta']
  c=float(self.trust[k]);o=float(self.overlap[k])
  if mode=='confidence':q=c
  elif mode=='overlap':q=1.-o
  else:q=c*(1.-o)**self.config['power']
  return .1*float(np.clip(q,0,1))
 def stats(self,events,prior_ids,vectors):
  out=[]
  for e in events:
   k=e['det_index'];valid=np.linalg.norm(vectors[k])>0;eligible=e['stage'] in ['birth','high','confirmation'] and valid;existing=e['track_id'] in prior_ids
   if not eligible:kind='no_EMA_write'
   else:kind='weighted_update' if existing else 'first_sample_initialization'
   out.append(dict(frame=e['frame'],track_id=e['track_id'],det_index=k,stage=e['stage'],kind=kind,confidence_trust=float(self.trust[k]),overlap_fraction=float(self.overlap[k]),beta=self.beta(e) if eligible and existing else None))
  return out

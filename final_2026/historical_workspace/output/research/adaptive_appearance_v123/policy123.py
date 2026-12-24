"""GT-free ambiguity weighting of the EXPLICIT prior, not frozen MLP inputs."""
import numpy as np
from features import assign

def weights(cos,mask,tau):
 if not np.isfinite(tau) or tau<=0:raise ValueError('tau must be positive')
 cos=np.asarray(cos);mask=np.asarray(mask,bool);nr,nc=mask.shape
 row=np.ones(nr);col=np.ones(nc);rg=np.full(nr,np.nan);cg=np.full(nc,np.nan)
 for i in range(nr):
  vals=cos[i,mask[i]]
  if len(vals)>=2:
   top=np.partition(vals,-2)[-2:];rg[i]=float(top.max()-top.min());row[i]=np.clip(rg[i]/tau,0.,1.)
 for j in range(nc):
  vals=cos[mask[:,j],j]
  if len(vals)>=2:
   top=np.partition(vals,-2)[-2:];cg[j]=float(top.max()-top.min());col[j]=np.clip(cg[j]/tau,0.,1.)
 w=np.minimum(row[:,None],col[None,:]);w[~mask]=1.
 return w,rg,cg

class Policy:
 def __init__(self,config):self.config=config;self.packets=[]
 def apply(self,t,stage,pool,indices,ov,pred,d,vectors,reward,allowed):
  if self.config is None:return reward,allowed
  templates=np.stack([t.gallery[q.id][0] if q.id in t.gallery else np.zeros(512,np.float32) for q in pool]);cos=np.clip(templates@vectors[indices].T,-1,1)
  mask=allowed&np.array([q.id in t.gallery for q in pool])[:,None]&(np.linalg.norm(vectors[indices],axis=1)>0)[None,:]
  rg=np.full(len(pool),np.nan);cg=np.full(len(indices),np.nan)
  if self.config['mode']=='adaptive':w,rg,cg=weights(cos,mask,self.config['tau'])
  else:w=np.full_like(reward,self.config['weight']);w[~mask]=1.
  minimum=t.config.high_iou if stage=='high' else t.config.low_iou
  geometry=np.log(np.maximum(ov,1e-8)/minimum);appearance=np.log(np.maximum(cos,1e-8)/.8)
  # R_old=A+L -> R_new=w*A+(1-w)*G+L. L is frozen and unchanged.
  new=reward.copy();changed=mask&(w<1.)
  new[changed]+=(1.-w[changed])*(geometry[changed]-appearance[changed])
  assert np.array_equal(new[~mask],reward[~mask]) and np.isfinite(new).all()
  baseline=assign(reward,allowed) if changed.any() else None
  self.packets.append(dict(frame=t.frame,stage=stage,ids=[q.id for q in pool],indices=list(indices),mask=mask.copy(),weights=w.copy(),row_gap=rg,column_gap=cg,changed_edges=int(changed.sum()),baseline_pairs=baseline,before=reward.copy(),after=new.copy(),allowed=allowed.copy(),overlap=ov.copy(),cos=cos.copy(),pre=[dict(id=q.id,last_seen=q.last_seen,state=q.state,recent=[(f,b.copy(),s) for f,b,s in q.history[-2:]]) for q in pool]))
  return new,allowed

 def drain(self,events):
  stats=[];debug=[]
  for packet in self.packets:
   ids=packet['ids'];indices=packet['indices'];stage=packet['stage'];mask=packet['mask'];w=packet['weights'][mask]
   after={(e['track_id'],e['det_index']) for e in events if e['stage']==stage and e['track_id'] in ids and e['det_index'] in indices}
   before=after if packet['baseline_pairs'] is None else {(ids[i],indices[j]) for i,j in packet['baseline_pairs']}
   a=packet['before'];b=packet['after'];flip=mask&(a<=0)&(b>0)
   stats.append(dict(frame=packet['frame'],stage=stage,valid_edges=int(mask.sum()),modified_edges=packet['changed_edges'],weight_sum=float(w.sum()),low_weight_edges=int((w<.25).sum()),baseline_rejected_now_positive=int(flip.sum()),removed_pairs=len(before-after),added_pairs=len(after-before),selected_now_positive_edges=sum(flip[ids.index(tid),indices.index(k)] for tid,k in after)))
   if before!=after:debug.append(dict(**packet,baseline_selected=sorted(before),actual_selected=sorted(after)))
  self.packets=[]
  return stats,debug

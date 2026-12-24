"""GT-free policies. Gate and appearance-write policies are never combined in this study."""
import numpy as np
from assignment import iou_matrix
D2_LIMIT=float(-2*np.log(.01))
COSINE_MIN=.80
OVERLAP_MAX=.30

def keep_unoverlapped(d,vectors=None):
 if not len(d):return np.zeros(0,bool)
 ov=iou_matrix(d[:,:4],d[:,:4]);np.fill_diagonal(ov,0.)
 return ov.max(1)<=OVERLAP_MAX

def guarded_observe(t,d,v,observe):
 events=t.events
 try:
  t.events=[e for e in events if e['frame']!=t.frame or t.appearance_keep[e['det_index']]]
  observe(t,d,v)
 finally:t.events=events

def gate_policy(stats,records):
 def call(t,stage,pool,indices,d,vectors,predictions,overlap,original):
  if stage not in ['high','recovery']:return original
  allowed=original.copy()
  for i,q in enumerate(pool):
   gap=t.frame-q.last_seen-1
   if not q.confirmed or gap<1 or q.id not in t.gallery:continue
   g=t.gallery[q.id][0];norm=float(np.linalg.norm(g))
   if norm==0:continue
   mean=(predictions[q.id][:2]+predictions[q.id][2:])/2
   S=(q.filter.H@q.filter.P@q.filter.H.T+q.filter.R)[:2,:2]
   delta=(d[indices,:2]+d[indices,2:4])/2-mean
   try:d2=np.einsum('ij,ji->i',delta,np.linalg.solve(S,delta.T))
   except np.linalg.LinAlgError:stats['singular_covariance']+=1;continue
   wh=np.maximum(q.box[2:]-q.box[:2],1.);ratio=(d[indices,2:4]-d[indices,:2])/wh;shape=((ratio>=.5)&(ratio<=2)).all(1);vv=vectors[indices];vn=np.linalg.norm(vv,axis=1);cos=np.divide(vv@g,vn*norm,out=np.zeros(len(indices)),where=vn>0);motion=np.isfinite(d2)&(d2<=D2_LIMIT);extra=~original[i]&motion&shape&(vn>0)&(cos>=COSINE_MIN)
   allowed[i]|=extra;stats['added_edges']+=int(extra.sum());stats['rows_with_added_edges']+=int(extra.any())
   for j in np.flatnonzero(extra):
    k=indices[j];records.append(dict(frame=t.frame,stage=stage,source_track=q.id,last_seen=q.last_seen,missing_gap=gap,det_index=k,prediction_IoU=float(overlap[i,j]),d2=float(d2[j]),cosine=float(cos[j]),source_frames=[int(f) for f,b,s in q.history[-2:]],source_boxes=[b.tolist() for f,b,s in q.history[-2:]],candidate_box=d[k,:4].tolist(),source_pred_box=predictions[q.id].tolist()))
  assert np.all(allowed|~original)
  return allowed
 return call

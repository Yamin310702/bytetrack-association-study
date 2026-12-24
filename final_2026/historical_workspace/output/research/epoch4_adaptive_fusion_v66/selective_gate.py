"""Retain original IoU edges; add uncertainty/appearance edges only for gap5..15."""
import numpy as np
def expand_gate(original,pool,indices,d,vectors,gallery,frame,mode):
 if mode!='selective':raise ValueError(mode)
 extra=np.zeros_like(original,bool)
 for i,t in enumerate(pool):
  gap=frame-t.last_seen-1
  if not 5<=gap<=15 or t.id not in gallery:continue
  ema,last,_=gallery[t.id];sw=t.box[2:]-t.box[:2]
  if (sw<=0).any() or np.linalg.norm(ema)==0 or np.linalg.norm(last)==0:continue
  boxes=d[indices,:4];vv=vectors[indices];centre=(boxes[:,:2]+boxes[:,2:])/2;mean=(t.filter.H@t.filter.x)[:2];S=(t.filter.H@t.filter.P@t.filter.H.T+t.filter.R)[:2,:2];r=centre-mean
  try:dist=np.einsum('ij,ji->i',r,np.linalg.solve(S,r.T))
  except np.linalg.LinAlgError:continue
  ratio=(boxes[:,2:]-boxes[:,:2])/sw;extra[i]=np.isfinite(dist)&(dist>=0)&(dist<=9.21034)&(vv@ema>=.70)&(vv@last>=.70)&(np.linalg.norm(vv,axis=1)>0)&(ratio>=.5).all(1)&(ratio<=2).all(1)
 added=extra&~original
 return original|extra,dict(added_edges=int(added.sum()),rows_with_added_edges=int(added.any(1).sum()),original_edges=int(original.sum()))

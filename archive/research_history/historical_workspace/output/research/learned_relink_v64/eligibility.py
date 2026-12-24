"""GT-free fixed residual candidate eligibility; no learned decisions here."""
import numpy as np
from assignment import iou_matrix
def candidate_mask(pool,indices,d,vectors,gallery,outputs):
 mask=np.zeros((len(pool),len(indices)),bool)
 if not len(pool) or not len(indices):return mask
 boxes=d[indices,:4];wh=boxes[:,2:]-boxes[:,:2];centres=(boxes[:,:2]+boxes[:,2:])/2;vv=vectors[indices]
 duplicate=iou_matrix(boxes,np.asarray(outputs,float).reshape(-1,7)[:,2:6]).max(1)>=.70 if len(outputs) else np.zeros(len(indices),bool)
 for i,t in enumerate(pool):
  if t.id not in gallery:continue
  ema,last,_=gallery[t.id];sw=t.box[2:]-t.box[:2]
  if (sw<=0).any() or np.linalg.norm(ema)==0 or np.linalg.norm(last)==0:continue
  mean=(t.filter.H@t.filter.x)[:2];S=(t.filter.H@t.filter.P@t.filter.H.T+t.filter.R)[:2,:2];residual=centres-mean
  try:maha=np.einsum('ij,ji->i',residual,np.linalg.solve(S,residual.T))
  except np.linalg.LinAlgError:continue
  ratio=wh/sw
  mask[i]=(np.isfinite(maha)&(maha>=0)&(maha<=9.21034)&(vv@ema>=.70)&(vv@last>=.70)&(np.linalg.norm(vv,axis=1)>0)&(ratio>=.5).all(1)&(ratio<=2.).all(1)&~duplicate)
 return mask

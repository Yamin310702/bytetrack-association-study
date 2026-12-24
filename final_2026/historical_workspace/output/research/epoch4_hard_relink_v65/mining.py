"""Numeric proposal/label helpers. Only anchor()/targets() consume offline GT owners."""
import numpy as np
from assignment import iou_matrix
def mining_mask(pool,indices,d,vectors,gallery,outputs):
 mask=np.zeros((len(pool),len(indices)),bool)
 if not pool or not indices:return mask
 boxes=d[indices,:4];wh=boxes[:,2:]-boxes[:,:2];centres=(boxes[:,:2]+boxes[:,2:])/2;vv=vectors[indices];duplicate=iou_matrix(boxes,np.asarray(outputs,float).reshape(-1,7)[:,2:6]).max(1)>=.70 if len(outputs) else np.zeros(len(indices),bool)
 for i,t in enumerate(pool):
  if t.id not in gallery:continue
  ema,last,_=gallery[t.id];sw=t.box[2:]-t.box[:2]
  if (sw<=0).any() or np.linalg.norm(ema)==0 or np.linalg.norm(last)==0:continue
  mean=(t.filter.H@t.filter.x)[:2];S=(t.filter.H@t.filter.P@t.filter.H.T+t.filter.R)[:2,:2];delta=centres-mean
  try:dist=np.einsum('ij,ji->i',delta,np.linalg.solve(S,delta.T))
  except np.linalg.LinAlgError:continue
  ratio=wh/sw;mask[i]=np.isfinite(dist)&(dist>=0)&(dist<=16)&(vv@ema>=.5)&(vv@last>=.5)&(np.linalg.norm(vv,axis=1)>0)&(ratio>=.5).all(1)&(ratio<=2).all(1)&~duplicate
 return mask
def anchor(snapshot,own):
 history=snapshot['history'];recent=[own(f,b) for f,b,_ in history[-2:]];when=snapshot['gallery_frame'];gb=snapshot['gallery_box'];go=own(when,gb) if gb is not None else None
 strict=recent[0] if len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==go else None
 hh=[h for h in history if h[0]<=when and h[2]>=.6][-2:];highowners=[own(f,b) for f,b,_ in hh];historical=highowners[0] if len(highowners)==2 and highowners[0] is not None and highowners[0]==highowners[1]==go else None
 return dict(strict=strict,historical=historical,recent_owners=recent,high_owners=highowners,high_frames=[int(h[0]) for h in hh],gallery_owner=go)
def targets(anchor_id,owners,present):
 if anchor_id not in present:return None
 y=np.array([-1 if x is None else int(x==anchor_id) for x in owners],np.int8)
 if not (y>=0).any() or (not (y==1).any() and any(x is None for x in owners)):return None
 return y

import numpy as np
from assignment import iou_matrix,hungarian
PAIR_NAMES=['EMA_cosine','last_high_cosine','IoU','dx_WH','dy_WH','log_width_ratio','log_height_ratio','distance_WH','det_score','gap_seconds','gallery_age_seconds','last_score','high_flag','row_cosine_margin','column_cosine_margin','log_candidates','sigma_x_WH','sigma_y_WH']
QUERY_NAMES=['gap_seconds','gallery_age_seconds','last_score','log_candidates','max_cosine','cosine_margin','max_IoU','sigma_x_WH','sigma_y_WH']
def make(pool,indices,d,vectors,predictions,gallery,frame,fps,overlap,allowed):
 nr,nc=allowed.shape;p=np.zeros((nr,nc,18),np.float32);q=np.zeros((nr,9),np.float32);templates=np.stack([gallery[t.id][0] if t.id in gallery else np.zeros(vectors.shape[1],np.float32) for t in pool]);cos=np.clip(templates@vectors[indices].T,-1,1);valid=np.linalg.norm(vectors[indices],axis=1)>0;has=np.array([t.id in gallery for t in pool]);mask=allowed&has[:,None]&valid[None,:]
 for i,t in enumerate(pool):
  assert t.last_seen<frame and all(h[0]<frame for h in t.history)
  ref=predictions[t.id];wh=t.box[2:]-t.box[:2];delta=((d[indices,:2]+d[indices,2:4])/2-(ref[:2]+ref[2:])/2)/wh;ratios=(d[indices,2:4]-d[indices,:2])/wh;gap=(frame-t.last_seen)/fps;score=t.history[-1][2];sx=np.sqrt(max(t.filter.P[0,0],0))/wh[0];sy=np.sqrt(max(t.filter.P[1,1],0))/wh[1]
  if t.id in gallery:
   ema,last,when=gallery[t.id];assert when<frame;lc=np.clip(vectors[indices]@last,-1,1);age=(frame-when)/fps
  else:lc=np.zeros(nc);age=gap
  cand=cos[i,mask[i]];rank=sorted(cand,reverse=True);top=float(rank[0]) if len(rank) else 0.;margin=float(rank[0]-rank[1]) if len(rank)>1 else 0.;count=int(mask[i].sum());q[i]=[gap,age,score,np.log1p(count),top,margin,float(overlap[i,allowed[i]].max()) if allowed[i].any() else 0,sx,sy]
  for j in np.flatnonzero(mask[i]):
   k=indices[j]
   row=cos[i,mask[i]& (np.arange(nc)!=j)];col=cos[mask[:,j]&(np.arange(nr)!=i),j];p[i,j]=[cos[i,j],lc[j],overlap[i,j],*delta[j],*np.log(ratios[j]),np.linalg.norm(delta[j]),d[k,4],gap,age,score,float(d[k,4]>=.6),cos[i,j]-row.max() if len(row) else 0,cos[i,j]-col.max() if len(col) else 0,np.log1p(count),sx,sy]
 return p,q,cos,mask

def assign(reward,allowed):
 nr,nc=allowed.shape;cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-reward,1e6);return [(i,j) for i,j in hungarian(cost) if j<nc and allowed[i,j] and reward[i,j]>0]

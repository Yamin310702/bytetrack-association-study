"""Deployment features contain ONLY current/past detector/tracker state. No GT imports."""
import numpy as np,torch
from assignment import iou_matrix
from features import make,PAIR_NAMES
NAMES=PAIR_NAMES+['tentative','log_observations','last_box_IoU','output_overlap','matched_gallery_cos','matched_current_cos','source_minus_matched_cos','other_source_gallery_similarity','other_source_gap_seconds','matched_box_overlap','V71_reward','original_low_eligible']
def propose(tracker,predictions,d,vectors,used_tracks,used_dets,outputs,base_predict):
 pool=[t for t in tracker.tracks if t.id not in used_tracks and t.id in tracker.gallery and (tracker.frame-t.last_seen-1<=15 if t.confirmed else t.last_seen==tracker.frame-1)];indices=[k for k in range(len(d)) if k not in used_dets and .1<=d[k,4]<.6]
 if not pool or not indices:return []
 overlap=iou_matrix([predictions[t.id] for t in pool],d[indices,:4]);allowed=np.zeros_like(overlap,dtype=bool);outboxes=np.array([r[2:6] for r in outputs],float).reshape(-1,4);dup=iou_matrix(d[indices,:4],outboxes).max(1) if len(outboxes) else np.zeros(len(indices))
 for i,t in enumerate(pool):
  ema,last,_=tracker.gallery[t.id];wh=np.maximum(t.box[2:]-t.box[:2],1e-6);ratio=(d[indices,2:4]-d[indices,:2])/wh
  allowed[i]=(overlap[i]>= (.2 if t.confirmed else .3))&(vectors[indices]@ema>=.6)&(vectors[indices]@last>=.55)&(ratio>=.5).all(1)&(ratio<=2).all(1)&(dup<.7)
 if not allowed.any():return []
 pf,qf,cos,mask=make(pool,indices,d,vectors,predictions,tracker.gallery,tracker.frame,tracker.fps,overlap,allowed);dp,dq=base_predict(pf,qf);reward=np.log(np.maximum(cos,1e-8)/.8)+dp-dq[:,None];rows=[];matched=[t for t in tracker.tracks if t.id in used_tracks]
 for i,t in enumerate(pool):
  g=tracker.gallery[t.id][0];others=[o for o in tracker.tracks if o.id!=t.id and o.id in tracker.gallery]
  similarity=[float(g@tracker.gallery[o.id][0]) for o in others];oi=int(np.argmax(similarity)) if similarity else None;similar=max(similarity,default=0.);othergap=(tracker.frame-others[oi].last_seen)/tracker.fps if oi is not None else 0.
  for j in np.flatnonzero(mask[i]):
   k=indices[j];mc=max((float(tracker.gallery[o.id][0]@vectors[k]) for o in matched if o.id in tracker.gallery),default=0.);mv=max((float(o.vector@vectors[k]) for o in matched if o.vector is not None),default=0.);mb=max((float(iou_matrix([o.box],d[[k],:4])[0,0]) for o in matched),default=0.);lastov=float(iou_matrix([t.box],d[[k],:4])[0,0]);extra=[float(not t.confirmed),np.log1p(len(t.history)),lastov,dup[j],mc,mv,cos[i,j]-mc,similar,othergap,mb,reward[i,j],float(t.confirmed and tracker.frame-t.last_seen-1<=4 and overlap[i,j]>=.5)];x=np.r_[pf[i,j],extra].astype(np.float32);assert len(x)==30 and np.isfinite(x).all();rows.append(dict(track_id=t.id,det_index=k,features=x,confirmed=t.confirmed,gap=tracker.frame-t.last_seen-1))
 return rows

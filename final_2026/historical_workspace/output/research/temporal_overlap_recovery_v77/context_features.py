"""Pure current/past-state features. No GT, dataset path, native identity or future access."""
import numpy as np
from assignment import iou_matrix
TEMPORAL_NAMES=['window5_count','consecutive_tail5','mean_observation_gap_seconds','max_observation_gap_seconds','window5_score_mean','window5_score_std','history_step_IoU_mean','history_step_IoU_min','vx_WH_per_second','vy_WH_per_second','candidate_constant_velocity_residual_WH','candidate_history_cos_mean','candidate_history_cos_min','history_adjacent_cos_min','past_crop_other_IoU_mean','past_crop_other_IoU_max']
OVERLAP_NAMES=['candidate_other_detection_IoU_max','log_other_detections_IoU_above_020','candidate_covered_fraction_max','overlap_detection_cos_max','candidate_other_track_predicted_IoU_max','candidate_other_track_gallery_cos_max','source_vs_other_gallery_cos_margin','source_other_track_predicted_IoU_max']
NAMES=TEMPORAL_NAMES+OVERLAP_NAMES
def normalized(v):
 v=np.asarray(v,np.float32);return v/max(float(np.linalg.norm(v)),1e-12)
def other_iou(d,k):
 ix=[j for j in range(len(d)) if j!=k and d[j,4]>=.1]
 return ix,iou_matrix(d[[k],:4],d[ix,:4])[0] if ix else np.zeros(0)
def remember(t,d,v):
 if not hasattr(t,'context_memory'):t.context_memory={}
 events={r['track_id']:r['det_index'] for r in t.events if r['frame']==t.frame}
 for tr in t.tracks:
  if tr.last_seen!=t.frame:continue
  k=events[tr.id];ix,ov=other_iou(d,k);entry=dict(frame=t.frame,box=tr.box.copy(),score=float(d[k,4]),vector=normalized(v[k]).copy(),other_IoU=float(ov.max()) if len(ov) else 0.)
  prior=t.context_memory.get(tr.id,[]);assert not prior or prior[-1]['frame']<t.frame;t.context_memory[tr.id]=(prior+[entry])[-5:]
 alive={tr.id for tr in t.tracks};t.context_memory={tid:history for tid,history in t.context_memory.items() if tid in alive}
def make(t,pred,d,v,tid,k):
 tr=next(tr for tr in t.tracks if tr.id==tid);history=t.context_memory.get(tid,[]);assert history and all(h['frame']<t.frame for h in history)
 hh=tr.history[-5:];assert len(hh)==len(history) and all(int(a[0])==h['frame'] and np.array_equal(a[1],h['box']) for a,h in zip(hh,history))
 frames=np.array([h['frame'] for h in history]);boxes=np.stack([h['box'] for h in history]);scores=np.array([h['score'] for h in history]);vec=np.stack([h['vector'] for h in history]);target=normalized(v[k]);wh=np.maximum(tr.box[2:]-tr.box[:2],1.);centres=(boxes[:,:2]+boxes[:,2:])/2;gaps=np.diff(frames);velocity=np.zeros(2);step=[];adj=[]
 if len(history)>1:
  velocity=(centres[-1]-centres[-2])/float(gaps[-1]);step=[float(iou_matrix([boxes[i]],boxes[[i+1]])[0,0]) for i in range(len(boxes)-1)];adj=np.sum(vec[:-1]*vec[1:],axis=1).tolist()
 tail=1
 for gap in gaps[::-1]:
  if gap!=1:break
  tail+=1
 expected=centres[-1]+velocity*(t.frame-frames[-1]);innovation=np.linalg.norm(((d[k,:2]+d[k,2:4])/2-expected)/wh);cos=vec@target;past_overlap=[h['other_IoU'] for h in history]
 temporal=[len(history)/5,tail/5,float(gaps.mean()/t.fps) if len(gaps) else 0.,float(gaps.max()/t.fps) if len(gaps) else 0.,float(scores.mean()),float(scores.std()),float(np.mean(step)) if step else 0.,float(min(step)) if step else 0.,*(velocity/wh*t.fps),float(innovation),float(cos.mean()),float(cos.min()),float(min(adj)) if adj else 0.,float(np.mean(past_overlap)),float(max(past_overlap))]
 ix,ov=other_iou(d,k);a=d[k,:4];area=max(float(np.maximum(a[2:]-a[:2],0).prod()),1e-9);coverage=np.maximum(np.minimum(a[2:],d[ix,2:4])-np.maximum(a[:2],d[ix,:2]),0).prod(1)/area if ix else np.zeros(0);near=[j for j,o in zip(ix,ov) if o>.1];near_cos=max((float(target@normalized(v[j])) for j in near),default=0.);others=[o for o in t.tracks if o.id!=tid and o.id in pred];other_boxes=[pred[o.id] for o in others];cand_track=float(iou_matrix([a],other_boxes).max()) if others else 0.;source_track=float(iou_matrix([pred[tid]],other_boxes).max()) if others else 0.;rival_cos=max((float(target@t.gallery[o.id][0]) for o in others if o.id in t.gallery),default=0.);source_cos=float(target@t.gallery[tid][0]);context=[float(ov.max()) if len(ov) else 0.,float(np.log1p((ov>.2).sum())),float(coverage.max()) if len(coverage) else 0.,near_cos,cand_track,rival_cos,source_cos-rival_cos,source_track];x=np.array(temporal+context,np.float32);assert x.shape==(24,) and np.isfinite(x).all();return x

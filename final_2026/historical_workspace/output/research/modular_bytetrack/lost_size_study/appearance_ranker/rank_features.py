"""Causal candidate-conditioned features and explicit no-match assignment."""
import numpy as np
from assignment import iou_matrix,hungarian
PAIR_NAMES=['cosine_EMA','cosine_last_high','IoU','dx_over_width','dy_over_height','log_width_ratio','log_height_ratio','normalized_distance','detector_score','gap_over_fps','gallery_age_over_fps','last_observation_score','high_score_flag','row_cosine_margin','column_cosine_margin','log_candidate_count','sigma_x_over_width','sigma_y_over_height']
QUERY_NAMES=['gap_over_fps','gallery_age_over_fps','last_observation_score','log_candidate_count','max_cosine','top_cosine_margin','max_IoU','sigma_x_over_width','sigma_y_over_height']

def features(pool,indices,d,vectors,predictions,gallery,last_high,frame,fps,allowed,cosine):
 nr,nc=allowed.shape;pair=np.zeros((nr,nc,18),np.float32);query=np.zeros((nr,9),np.float32);overlap=iou_matrix([predictions[t.id] for t in pool],d[indices,:4])
 for i,t in enumerate(pool):
  assert t.history and all(f<frame for f,b,s in t.history) and gallery[t.id][1]<frame
  size=t.box[2:]-t.box[:2];ref=predictions[t.id];delta=((d[indices,:2]+d[indices,2:4])/2-(ref[:2]+ref[2:])/2)/size;ratios=(d[indices,2:4]-d[indices,:2])/size
  gap=(frame-t.last_seen-1)/fps;age=(frame-gallery[t.id][1])/fps;score=t.history[-1][2];count=int(allowed[i].sum());sx=np.sqrt(max(t.filter.P[0,0],0))/size[0];sy=np.sqrt(max(t.filter.P[1,1],0))/size[1]
  high=last_high.get(t.id,gallery[t.id]);assert high[1]<frame;lastcos=vectors[indices]@high[0];ranked=sorted(cosine[i,allowed[i]],reverse=True)
  top=float(ranked[0]) if ranked else 0.;margin=float(ranked[0]-ranked[1]) if len(ranked)>1 else 0.;max_iou=float(overlap[i,allowed[i]].max()) if count else 0.
  query[i]=[gap,age,score,np.log1p(count),top,margin,max_iou,sx,sy]
  for j,k in enumerate(indices):
   othersrow=[cosine[i,z] for z in np.flatnonzero(allowed[i]) if z!=j];otherscol=[cosine[z,j] for z in np.flatnonzero(allowed[:,j]) if z!=i]
   rm=float(cosine[i,j]-max(othersrow)) if othersrow else 0.;cm=float(cosine[i,j]-max(otherscol)) if otherscol else 0.
   pair[i,j]=[cosine[i,j],lastcos[j],overlap[i,j],*delta[j],*np.log(ratios[j]),np.linalg.norm(delta[j]),d[k,4],gap,age,score,float(d[k,4]>=.6),rm,cm,np.log1p(count),sx,sy]
 return pair,query

def assign(cosine,allowed,pair_delta,no_match_delta,bias=0.):
 nr,nc=allowed.shape
 if not nr or not nc:return []
 if np.shape(pair_delta)!=(nr,nc) or np.shape(no_match_delta)!=(nr,) or not np.isfinite(pair_delta).all() or not np.isfinite(no_match_delta).all():raise ValueError('Invalid MLP residuals')
 from ranker_tracker import appearance_assignment
 if bias==0 and not np.any(pair_delta) and not np.any(no_match_delta):return appearance_assignment(cosine,allowed,.8,0.)
 logits=np.log(np.maximum(np.asarray(cosine,float),1e-8))-np.log(.8)+pair_delta-no_match_delta[:,None]-bias
 cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-logits,1e6)
 return [(i,j) for i,j in hungarian(cost) if j<nc and allowed[i,j] and logits[i,j]>0]

"""V138 bounded inference history, copied from the frozen Stream.
Only numerical-model change prevention: full observation count is stored as an
integer, so np.log1p(total observations) is identical after keeping two records.
recent_refs is audit-only metadata, now limited to retained records; it is not
consumed by V138 model heads, eligibility, assignment, or ID decoding.
All EMA arithmetic, confidence rules, candidate ordering and lifetimes are intact.
"""
"""Original V95 Stream with configurable re-link-only source lifetime."""
"""Streaming GT-free candidate construction shared by data collection and inference."""
import numpy as np,collections
from assignment import iou_matrix
PAIR_NAMES=['EMA_cos_birth','EMA_cos_current','EMA_cos_min','last_high_cos_birth','last_high_cos_current','high_cos_max','source_high_consistency','new_pair_cos','prediction_IoU','source_box_IoU','dx_WH','dy_WH','distance_WH','log_width_ratio','log_height_ratio','gap_seconds','gallery_age_seconds','source_recent_IoU','source_last_score','birth_score','current_score','source_occupied','source_temporal_overlap','memory_ready','source_age_seconds','log_source_observations']
QUERY_NAMES=['eligible_count_log','candidate_count_log','max_min_cos','cos_margin','max_prediction_IoU','min_distance_WH','new_pair_cos','birth_score','current_score','mean_source_consistency','oldest_gap_seconds','max_EMA_current']
class BoundedStream:
 def __init__(self,fps):self.fps=fps;self.hist=collections.defaultdict(list);self.gallery={};self.birth={};self.observation_counts=collections.defaultdict(int)
 def queries(self,fr,stage,d,v):
  f=fr['frame'];active={int(r[1]) for r in np.asarray(fr['outputs']).reshape(-1,7)};pre={q['id']:q for q in fr['pre']};pred={} if stage is None else dict(zip(stage['ids'],stage['predictions']));out=[]
  for ev in fr['events']:
   new=ev['track_id'];prev=self.hist[new]
   if ev['stage']!='confirmation' or new not in active or self.birth.get(new)!=f-1 or len(prev)!=1:continue
   k=ev['det_index'];b=d[k,:4];u=v[k];z=prev[0];u0=z['vector'];b0=z['box']
   if z['score']<.6 or float(d[k,4])<.6 or np.linalg.norm(u)==0 or np.linalg.norm(u0)==0:continue
   cs=[]
   for old,s in sorted(pre.items()):
    if old==new or not s['confirmed'] or self.birth.get(old,f)>=self.birth[new] or f-s['last_seen']-1>self.max_source_missed or old not in self.gallery or old not in pred:continue
    g=self.gallery[old];high=g['high'];hh=self.hist[old];wh=np.maximum(s['box'][2:]-s['box'][:2],1.);dd=((b[:2]+b[2:])/2-(pred[old][:2]+pred[old][2:])/2)/wh;ratio=(b[2:]-b[:2])/wh;cos0=float(g['ema']@u0);cos1=float(g['ema']@u);last=high[-1]['vector'];hcons=float(high[-1]['vector']@high[-2]['vector']) if len(high)>=2 else 0.;ready=len(high)>=2;occupied=old in active;overlap=s['last_seen']>=self.birth[new];allowed=ready and not occupied and not overlap
    recentIoU=float(iou_matrix([hh[-2]['box']],[hh[-1]['box']])[0,0]) if len(hh)>=2 else 0.;ov=float(iou_matrix([pred[old]],[b])[0,0]);srcov=float(iou_matrix([s['box']],[b])[0,0]);hc=max(float(r['vector']@u) for r in high);x=[cos0,cos1,min(cos0,cos1),float(last@u0),float(last@u),hc,hcons,float(u0@u),ov,srcov,*dd,float(np.linalg.norm(dd)),*np.log(np.maximum(ratio,1e-4)),(f-s['last_seen'])/self.fps,(f-high[-1]['frame'])/self.fps,recentIoU,hh[-1]['score'],z['score'],float(d[k,4]),float(occupied),float(overlap),float(ready),(f-self.birth[old])/self.fps,np.log1p(self.observation_counts[old])];assert len(x)==len(PAIR_NAMES)
    cs.append(dict(old_ID=old,x=np.array(x,np.float32),allowed=allowed,occupied=occupied,temporal_overlap=overlap,memory_ready=ready,high_refs=[(r['frame'],r['det_index']) for r in high],recent_refs=[(r['frame'],r['det_index']) for r in hh if r['frame']>=high[0]['frame']]))
   xx=np.array([r['x'] for r in cs],np.float32).reshape(-1,len(PAIR_NAMES));al=np.array([r['allowed'] for r in cs],dtype=bool);eligible=xx[al];cos=sorted(eligible[:,2],reverse=True) if len(eligible) else [];q=[np.log1p(int(al.sum())),np.log1p(len(cs)),float(cos[0]) if cos else 0.,float(cos[0]-cos[1]) if len(cos)>1 else 0.,float(eligible[:,8].max()) if len(eligible) else 0.,float(eligible[:,12].min()) if len(eligible) else 10.,float(u0@u),z['score'],float(d[k,4]),float(eligible[:,6].mean()) if len(eligible) else 0.,float(eligible[:,15].max()) if len(eligible) else 0.,float(eligible[:,1].max()) if len(eligible) else 0.];assert len(q)==len(QUERY_NAMES)
   out.append(dict(frame=f,new_ID=new,birth=self.birth[new],new_refs=[(z['frame'],z['det_index']),(f,k)],candidates=cs,pair=xx,allowed=al,query=np.array(q,np.float32)))
  return out
 def step(self,events,d,v):
  for ev in events:
   tid=ev['track_id'];k=ev['det_index'];r=dict(frame=ev['frame'],det_index=k,box=d[k,:4].copy(),score=float(d[k,4]),vector=v[k].copy());self.hist[tid].append(r);self.observation_counts[tid]+=1;self.hist[tid]=self.hist[tid][-2:]
   if ev['stage']=='birth':self.birth[tid]=ev['frame']
   if ev['stage'] in ['birth','high','confirmation'] and np.linalg.norm(v[k])>0:
    ema=v[k].copy();old=self.gallery.get(tid)
    if old:ema=.9*old['ema']+.1*ema;ema/=np.linalg.norm(ema)
    self.gallery[tid]=dict(ema=ema,high=((old['high'] if old else [])+[r])[-2:])

"""Passive expired-source archive and GT-free, age-dependent action guard."""
import copy
import numpy as np
from matching_geometry import hold_observed_size
from decoder96 import snapshot

class Archive:
 def __init__(self,fps,seconds=2.):self.fps=fps;self.limit=int(round(seconds*fps));self.tracks={};self.newly_expired=0
 def step_before_update(self,t):
  f=t.frame+1;ttl=t.config.max_missed
  for q in t.tracks:
   gap=f-q.last_seen-1
   if q.confirmed and ttl<gap<=self.limit and q.id not in self.tracks:self.tracks[q.id]=copy.deepcopy(q);self.newly_expired+=1
  self.tracks={tid:q for tid,q in self.tracks.items() if f-q.last_seen-1<=self.limit}
  predictions={}
  for tid,q in self.tracks.items():predictions[tid]=hold_observed_size(q.filter.predict(),q.box)
  return [snapshot(q) for q in self.tracks.values()],predictions

def guard(queries,fps,slope):
 if slope is None:return queries,[]
 out=[];logs=[]
 for i,q in enumerate(queries):
  allowed=np.array([r['allowed'] for r in q['candidates']],bool);sim=q['pair'][:,2];candidates=[]
  for j,r in enumerate(q['candidates']):
   r=dict(r)
   if allowed[j]:
    rivals=sim[allowed&(np.arange(len(sim))!=j)].tolist()
    for ii,other in enumerate(queries):
     if ii==i:continue
     rivals.extend(float(other['pair'][jj,2]) for jj,rr in enumerate(other['candidates']) if rr['old_ID']==r['old_ID'] and rr['allowed'])
    competitor=max([.8]+rivals);gap=max(0.,float(r['gap_frames'])/fps);required=slope*gap;margin=float(sim[j])-competitor
    r['allowed']=bool(margin>=required)
    logs.append(dict(frame=q['frame'],new_ID=q['new_ID'],old_ID=r['old_ID'],gap_frames=r['gap_frames'],gap_seconds=gap,similarity=float(sim[j]),competitor=competitor,margin=margin,required_margin=required,passes_age_guard=r['allowed']))
   candidates.append(r)
  r=dict(q);r['candidates']=candidates;r['allowed']=np.array([z['allowed'] for z in candidates],bool);out.append(r)
 return out,logs

def extended_inputs(fr,stage,archive_pre,archive_predictions):
 # No raw tracker mutation; passive sources enter only the re-link Stream.
 pre={q['id']:q for q in fr['pre']};pre.update({q['id']:q for q in archive_pre})
 predictions={} if stage is None else dict(zip(stage['ids'],stage['predictions']))
 predictions.update(archive_predictions)
 return dict(fr,pre=list(pre.values())),dict(ids=list(predictions),predictions=np.array(list(predictions.values())).reshape(-1,4))

def add_metadata(queries,pre,f):
 states={q['id']:q for q in pre}
 for q in queries:
  for r in q['candidates']:r['gap_frames']=int(f-states[r['old_ID']]['last_seen']-1)
 return queries

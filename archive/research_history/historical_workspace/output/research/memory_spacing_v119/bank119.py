"""Original Bank114 step; only the minimum-spacing expression is configurable.
FPS remains real for age metadata. Default None reproduces original spacing.
"""
import numpy as np
from bank114 import Bank as BaseBank
class Bank(BaseBank):
 def __init__(self,fps,capacity=8,overlap_limit=1.,minimum_spacing=None):
  super().__init__(fps,capacity,overlap_limit)
  self.minimum_spacing=max(1,round(.1*fps)) if minimum_spacing is None else int(minimum_spacing)
  assert self.minimum_spacing>=1
 def step(self,events,d,v,frame):
  ok,quality,overlap=self.quality(d)
  for ev in events:
   k=ev['det_index'];tid=ev['track_id'];self.good[frame,k]=bool(ok[k]);self.stats['event_observations']+=1
   if ev['stage'] not in ['birth','high','confirmation']:continue
   self.stats['high_write_opportunities']+=1
   if not ok[k] or np.linalg.norm(v[k])==0:self.stats['quality_rejected']+=1;continue
   hh=self.entries.setdefault(tid,[])
   if hh and frame-max(x['frame'] for x in hh)<self.minimum_spacing:self.stats['spacing_rejected']+=1;continue
   x=dict(frame=frame,det_index=k,vector=v[k].copy(),quality=float(quality[k]),score=float(d[k,4]),overlap=float(overlap[k]));slot=None;reason='initial'
   if len(hh)>=2:
    cos=np.array([x['vector']@z['vector'] for z in hh]);closest=int(cos.argmax())
    if cos[closest]>.95:
     if x['quality']<=hh[closest]['quality']:self.stats['duplicate_rejected']+=1;continue
     slot=closest;reason='better_same_view'
    elif len(hh)>=self.capacity:
     slot=min(range(len(hh)),key=lambda j:(hh[j]['quality'],hh[j]['frame']))
     if x['quality']<=hh[slot]['quality']:self.stats['full_lower_quality_rejected']+=1;continue
     reason='better_diverse_view'
    else:reason='diverse_view'
   if slot is None:hh.append(x)
   else:hh[slot]=x
   assert len(hh)<=self.capacity;self.stats['writes']+=1;self.writes.append(dict(frame=frame,track_id=tid,det_index=k,quality=x['quality'],overlap=x['overlap'],reason=reason))
  # Quality flags only needed for birth/current consecutive confirmation; no full-video flag archive.
  self.good={k:z for k,z in self.good.items() if k[0]>=frame-1}

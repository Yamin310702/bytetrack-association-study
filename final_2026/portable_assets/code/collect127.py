"""Causal reconstruction without any images or GT reads."""
# Historical plan / CLI removed for portable inference.
import numpy as np,gzip,pickle,collections,time
from kalman import KalmanFilter
from matching_geometry import hold_observed_size
from features96 import Stream as Stock
from stream125 import Stream
from age125 import extended_inputs,add_metadata
from decoder96 import export
class Replica:
 def __init__(self,fps):self.fps=int(fps);self.tracks={};self.checked=0;self.maxerror=0.
 def before(self,f,fr,hi):
  self.tracks={i:r for i,r in self.tracks.items() if f-r['last_seen']-1<=(2*self.fps if r['confirmed'] else 0)}
  predictions={}
  for tid,r in self.tracks.items():
   b=r['filter'].predict();predictions[tid]=hold_observed_size(b,r['box']) if r['state']=='lost' else b
  for r in fr['pre']:
   if r['id'] in self.tracks:
    z=self.tracks[r['id']];assert r['last_seen']==z['last_seen'] and np.array_equal(r['box'],z['box'])
  if hi:
   for tid,b in zip(hi['ids'],hi['predictions']):
    r=self.tracks[tid];g=f-r['last_seen']-1
    if g==0 or g>4:
     error=float(np.max(np.abs(predictions[tid]-b)));self.maxerror=max(self.maxerror,error);self.checked+=1;assert error<1e-8,(f,tid,g,error)
  old=[dict(id=i,box=r['box'],last_seen=r['last_seen'],confirmed=True,state='lost',recent=[]) for i,r in self.tracks.items() if r['confirmed'] and self.fps<f-r['last_seen']-1<=2*self.fps]
  return old,{r['id']:predictions[r['id']] for r in old}
 def after(self,f,events,d):
  for r in self.tracks.values():r['state']='lost'
  for e in events:
   tid=e['track_id'];box=d[e['det_index'],:4].astype(float).copy()
   if e['stage']=='birth':self.tracks[tid]=dict(filter=KalmanFilter(box),box=box,last_seen=f,confirmed=f==1,state='tracked')
   else:
    r=self.tracks[tid];r['filter'].update(box);r.update(box=box,last_seen=f,confirmed=True,state='tracked')
  self.tracks={i:r for i,r in self.tracks.items() if r['confirmed'] or r['last_seen']==f}
def equal(a,b):
 assert len(a)==len(b)
 for x,y in zip(a,b):
  assert x['new_ID']==y['new_ID'] and [r['old_ID'] for r in x['candidates']]==[r['old_ID'] for r in y['candidates']]
  for k in ['pair','query','allowed']:assert np.array_equal(x[k],y[k]),(x['frame'],k)
# Historical plan / CLI removed for portable inference.
# Historical plan / CLI removed for portable inference.

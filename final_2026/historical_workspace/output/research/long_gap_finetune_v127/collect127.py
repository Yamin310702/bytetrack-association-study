"""Causal reconstruction without any images or GT reads."""
import common127 as c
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
def main():
 p=c.verify();assert not (c.OUT/'collection_started.json').exists();c.save(c.OUT/'collection_started.json',dict(GT_read=False));checks=[];files=[];layout={};start=time.perf_counter()
 for inp in p['inputs']:
  seq=inp['scene'];fps=inp['fps'];N=inp['frames'];layout[seq]=dict(validation_frames=N,first_original_frame=1)
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();vv=z['reid'].copy();off=z['offsets'].copy()
  stock=Stock(fps);ext=Stream(fps);ext.max_source_missed=int(2*fps);rep=Replica(fps);rows=[];qcount=0;exact=0;refs={}
  if seq in p['scenes']:
   with gzip.open(c.reference.OUT/'query_diagnostics'/f'{seq}.pkl.gz','rb') as h:
    while True:
     try:r=pickle.load(h);refs[r['frame']]=r
     except EOFError:break
  path=c.OUT/'replay'/f'{seq}.pkl.gz';path.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(path,'wb',compresslevel=2) as h:
   for fr,hi in c.data.frames(seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];ap,apr=rep.before(f,fr,hi);fx,hx=extended_inputs(fr,hi,ap,apr)
    qs=add_metadata(stock.queries(fr,hi,d,v),fr['pre'],f);qx=add_metadata(ext.queries(fx,hx,d,v),fx['pre'],f)
    assert [q['new_ID'] for q in qs]==[q['new_ID'] for q in qx]
    if f in refs:equal(qs,refs[f]['stock']);equal(qx,refs[f]['extended']);exact+=1
    raw=np.asarray(fr['outputs']).reshape(-1,7);rows.extend(export(raw));pickle.dump(dict(frame=f,outputs=raw,stock=qs,extended=qx),h,protocol=5);qcount+=len(qs)
    stock.step(fr['events'],d,v);ext.step(fr['events'],d,v);rep.after(f,fr['events'],d)
   assert f==N
  if seq in p['scenes']:
   ref=np.loadtxt(c.ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);rr=np.array(rows);rr=rr[rr[:,0]<=p['train_end'][seq]];assert np.array_equal(rr,ref)
  files.append(c.put('mining','V82',seq,rows));files.append(dict(path=str(path),sha256=c.sha(path)))
  checks.append(dict(scene=seq,frames=N,queries=qcount,KF_predictions_verified=rep.checked,max_KF_error=rep.maxerror,V125_query_frames_exact=exact));c.save(c.OUT/'collection_partial.json',dict(checks=checks,files=files));print('COLLECT',checks[-1],flush=True)
 c.save(c.OUT/'layout_mining.json',layout);c.save(c.OUT/'collection_lock.json',dict(checks=checks,files=files,GT_read=False,seconds=time.perf_counter()-start));print('FEATURE LOCKED',flush=True)
if __name__=='__main__':main()

"""All features are computed BEFORE applying current events to source history."""
# Historical plan / CLI removed for portable inference.
import numpy as np,collections
from assignment import iou_matrix
class Context:
 def __init__(self,fps):self.fps=fps;self.hist=collections.defaultdict(list);self.gallery={}
 def source(self,tid,f):
  hh=self.hist[tid][-12:];v=np.array([r['vector'] for r in hh]);s=np.array([r['score'] for r in hh]);b=np.array([r['box'] for r in hh]);g=self.gallery.get(tid);ema=g['ema'] if g else np.zeros(512);con=np.sum(v[1:]*v[:-1],axis=1);pair=(v@v.T)[np.triu_indices(len(v),1)];mean=v[-4:].mean(0);mean/=max(np.linalg.norm(mean),1e-8);wh=np.maximum(b[:-1,2:]-b[:-1,:2],1);cent=(b[:,:2]+b[:,2:])/2;jump=np.linalg.norm((cent[1:]-cent[:-1])/wh,axis=1) if len(b)>1 else np.zeros(0);over=[r['overlap'] for r in hh]
  x=[np.log1p(len(hh)),float((s>=.6).mean()),float(s.mean()),float(s.min()),float(s[-1]),float(con.min()) if len(con) else 0,float(con.mean()) if len(con) else 0,float(v[-1]@ema),float(v[-1]@v[0]),float(mean@ema),float(pair.mean()) if len(pair) else 0,float(pair.min()) if len(pair) else 0,float(jump.max()) if len(jump) else 0,float(jump.mean()) if len(jump) else 0,min(1.,max(0.,(f-hh[-1]['frame']-1)/(2*self.fps))),min(1.,(f-g['high_frame'])/(2*self.fps)) if g else 1.,max(over),float(np.mean(over))];assert len(x)==18
  return np.array(x,np.float32),[(r['frame'],r['det_index']) for r in hh]
 def queries(self,qs,d,v,f):
  out=[]
  for q in qs:
   xx=[];sources=[];refs=[];rivals=[]
   for j,r in enumerate(q['candidates']):
    old=r['old_ID'];src,ref=self.source(old,f);own=float(q['pair'][j,2]);other=[float(q['pair'][k,2]) for k,z in enumerate(q['candidates']) if k!=j and z['allowed']];oq=[float(zq['pair'][k,2]) for zq in qs if zq['new_ID']!=q['new_ID'] for k,z in enumerate(zq['candidates']) if z['old_ID']==old and z['allowed']];mask=np.ones(len(v),bool);mask[q['new_refs'][-1][1]]=False;cos=v[mask]@self.gallery[old]['ema'] if old in self.gallery else np.zeros(int(mask.sum()));mx=float(cos.max()) if len(cos) else 0.;a=max(other,default=0.);b=max(oq,default=0.);rv=np.array([a,own-a,b,own-b,np.log1p(len(oq)),mx,float(q['pair'][j,1])-mx,np.log1p(int((cos>=.8).sum()))],np.float32)
    xx.append(np.concatenate([q['pair'][j],q['query'],src,rv]));sources.append(src);refs.append(ref);rivals.append(rv)
   z=dict(q,context=np.array(xx,np.float32).reshape(-1,64),source=np.array(sources,np.float32).reshape(-1,18),source_refs=refs,rivalry=np.array(rivals,np.float32).reshape(-1,8));out.append(z)
  return out
 def step(self,events,d,v):
  ov=iou_matrix(d[:,:4],d[:,:4]) if len(d) else np.empty((0,0));np.fill_diagonal(ov,0)
  for e in events:
   k=e['det_index'];tid=e['track_id'];self.hist[tid].append(dict(frame=e['frame'],det_index=k,box=d[k,:4].copy(),score=float(d[k,4]),vector=v[k].copy(),overlap=float(ov[k].max()) if len(d) else 0.))
   if e['stage'] in ['birth','high','confirmation'] and np.linalg.norm(v[k])>0:
    ema=v[k].copy()
    if tid in self.gallery:ema=.9*self.gallery[tid]['ema']+.1*ema;ema/=np.linalg.norm(ema)
    self.gallery[tid]=dict(ema=ema,high_frame=e['frame'])

"""Change only target reading overlap cutoff; do not alter source Bank writes."""
import numpy as np
class ReadFlags:
 def __init__(self):self.past={}
 def quality(self,d):
  wh=np.maximum(d[:,2:4]-d[:,:2],0);area=wh.prod(1);interwh=np.maximum(np.minimum(d[:,None,2:4],d[None,:,2:4])-np.maximum(d[:,None,:2],d[None,:,:2]),0);inter=interwh.prod(2);np.fill_diagonal(inter,0);ov=inter/np.maximum(area[:,None],1e-9);ov[:,d[:,4]<.6]=0;overlap=ov.max(1) if len(d) else np.zeros(0);return (d[:,4]>=.6)&(wh.min(1)>=16)&(overlap<=1.)
 def step(self,events,d,frame):
  ok=self.quality(d)
  for ev in events:self.past[frame,ev['det_index']]=bool(ok[ev['det_index']])
  self.past={k:v for k,v in self.past.items() if k[0]>=frame-1}
 def enrich(self,queries,stream,bank,d,v,frame):
  ok=self.quality(d);out=[]
  for q in queries:
   K=len(q['candidates']);mem=np.zeros((K,8,512),np.float32);meta=np.zeros((K,8,2),np.float32);mask=np.zeros((K,8),bool);refs={};targetok=all(bool(ok[k]) if f==frame else self.past.get((f,k),False) for f,k in q['new_refs'])
   for j,c in enumerate(q['candidates']):
    hh=sorted(bank.entries.get(c['old_ID'],[]),key=lambda z:z['frame'])
    if not c['allowed'] or not targetok or len(hh)<2:continue
    assert all(z['frame']<frame for z in hh)
    for k,z in enumerate(hh):mem[j,k]=z['vector'];meta[j,k]=[z['quality'],min((frame-z['frame'])/bank.fps,10.)];mask[j,k]=True
    refs[c['old_ID']]=[(z['frame'],z['det_index']) for z in hh]
   cur=np.stack([stream.hist[q['new_ID']][0]['vector'],v[q['new_refs'][-1][1]]]).astype(np.float32);out.append(dict(memory=mem,meta=meta,mask=mask,current=cur,refs=refs))
  return out

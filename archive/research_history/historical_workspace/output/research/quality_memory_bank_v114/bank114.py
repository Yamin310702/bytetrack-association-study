"""GT-free causal sidecar; original V82 states and V95 action eligibility unchanged."""
import numpy as np,collections
class Bank:
 def __init__(self,fps,capacity,overlap_limit):self.fps=fps;self.capacity=capacity;self.limit=overlap_limit;self.entries={};self.good={};self.stats=collections.Counter();self.writes=[]
 def quality(self,d):
  b=d[:,:4];wh=np.maximum(b[:,2:]-b[:,:2],0);area=wh.prod(1);interwh=np.maximum(np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2]),0);inter=interwh.prod(2);np.fill_diagonal(inter,0);frac=inter/np.maximum(area[:,None],1e-9);frac[:,d[:,4]<.6]=0;overlap=frac.max(1) if len(d) else np.zeros(0);ok=(d[:,4]>=.6)&(wh.min(1)>=16)&(overlap<=self.limit);return ok,d[:,4]*(1-overlap),overlap
 def modify(self,queries,stream,frame):
  out=[]
  for q in queries:
   r=dict(q);p=q['pair'].copy();qq=q['query'].copy();used={};targetok=all(self.good.get(tuple(ref),False) for ref in q['new_refs'])
   for j,c in enumerate(q['candidates']):
    hh=self.entries.get(c['old_ID'],[])
    if not targetok or len(hh)<2:continue
    assert all(x['frame']<frame for x in hh);u0=stream.hist[q['new_ID']][0]['vector'];u1=q['_current_vector'];vs=np.stack([x['vector'] for x in hh]);weights=np.array([x['quality'] for x in hh],np.float32);proto=(vs*weights[:,None]).sum(0);proto/=max(float(np.linalg.norm(proto)),1e-12);last=sorted(hh,key=lambda x:x['frame']);a=float(proto@u0);b=float(proto@u1);p[j,[0,1,2,3,4,5,6,16]]=[a,b,min(a,b),float(last[-1]['vector']@u0),float(last[-1]['vector']@u1),float((vs@u1).max()),float(last[-1]['vector']@last[-2]['vector']),(frame-last[-1]['frame'])/self.fps];used[c['old_ID']]=[(x['frame'],x['det_index']) for x in last];self.stats['modified_pairs']+=1;self.stats['modified_eligible_pairs']+=int(c['allowed'])
   eligible=p[q['allowed']];cos=sorted(eligible[:,2],reverse=True) if len(eligible) else []
   if used:
    qq[2]=float(cos[0]) if cos else 0;qq[3]=float(cos[0]-cos[1]) if len(cos)>1 else 0;qq[9]=float(eligible[:,6].mean()) if len(eligible) else 0;qq[11]=float(eligible[:,1].max()) if len(eligible) else 0;self.stats['modified_queries']+=1
   r.update(pair=p,query=qq,bank_refs=used);r.pop('_current_vector',None);out.append(r)
  return out
 def prepare(self,queries,d,v):
  ok,_,_=self.quality(d)
  for q in queries:
   f,k=q['new_refs'][-1];self.good[f,k]=bool(ok[k]);q['_current_vector']=v[k]
 def step(self,events,d,v,frame):
  ok,quality,overlap=self.quality(d)
  for ev in events:
   k=ev['det_index'];tid=ev['track_id'];self.good[frame,k]=bool(ok[k]);self.stats['event_observations']+=1
   if ev['stage'] not in ['birth','high','confirmation']:continue
   self.stats['high_write_opportunities']+=1
   if not ok[k] or np.linalg.norm(v[k])==0:self.stats['quality_rejected']+=1;continue
   hh=self.entries.setdefault(tid,[])
   if hh and frame-max(x['frame'] for x in hh)<max(1,round(.1*self.fps)):self.stats['spacing_rejected']+=1;continue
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

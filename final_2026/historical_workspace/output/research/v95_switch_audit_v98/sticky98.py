"""Exact V95 global no-match decoding, factored for frozen live validation."""
import numpy as np,torch,collections
from features import assign
class Decoder:
 def __init__(self,models,biases):self.models=models;self.biases=biases;self.aliases={s:{} for s in models};self.actions=[];self.decisions=[];self.collisions=[];self.fresh={s:1000000 for s in models}
 def apply(self,frame,raw,queries):
  active={int(r[1]) for r in raw};out={}
  for seed,m in self.models.items():
   al=self.aliases[seed];bias=self.biases[seed]
   if bias is not None and queries:
    sources=sorted({r['old_ID'] for q in queries for r in q['candidates']});reward=np.zeros((len(queries),len(sources)));allowed=np.zeros_like(reward,bool)
    for i,q in enumerate(queries):
     with torch.inference_mode():sc,no=m(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
     scores=sc.numpy()[0];nomatch=float(no[0])
     for j,r in enumerate(q['candidates']):
      old=r['old_ID'];col=sources.index(old);allowed[i,col]=r['allowed'] and q['new_ID'] not in al and q['new_ID'] not in al.values() and old not in al and old not in al.values();reward[i,col]=float(scores[j])-nomatch-bias
     self.decisions.append(dict(seed=seed,frame=frame,new_ID=q['new_ID'],no_match=nomatch,bias=bias,eligible_count=int(allowed[i].sum()),max_advantage=float(reward[i,allowed[i]].max()) if allowed[i].any() else None))
    for i,j in assign(reward,allowed):
     new=queries[i]['new_ID'];old=sources[j];al[new]=old;self.actions.append(dict(seed=seed,frame=frame,new_ID=new,old_ID=old,advantage=float(reward[i,j]),bias=bias))
   groups=collections.defaultdict(list)
   for tid in active:groups[al.get(tid,tid)].append(tid)
   for canonical,tids in groups.items():
    if len(tids)>1:
     claimants=[tid for tid in tids if tid in al]
     assert len(claimants)==1
     for tid in tids:
      if tid!=claimants[0]:
       assert tid<1000000
       self.collisions.append(dict(seed=seed,frame=frame,new_ID=tid,old_ID=canonical))
       al[tid]=self.fresh[seed];self.fresh[seed]+=1
   rr=raw.copy()
   for r in rr:r[1]=al.get(int(r[1]),int(r[1]))
   assert len({int(r[1]) for r in rr})==len(rr) and np.array_equal(rr[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]]);out[seed]=rr
  return out

def snapshot(q):return dict(id=q.id,box=q.box.copy(),last_seen=q.last_seen,confirmed=q.confirmed,state=q.state,recent=[(f,b.copy(),s) for f,b,s in q.history[-2:]])
def export(raw):return [[int(ff),int(tid),l,t,r-l,b-t,s,-1,-1,-1] for ff,tid,l,t,r,b,s in raw]

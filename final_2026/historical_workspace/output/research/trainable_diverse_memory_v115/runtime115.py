import numpy as np,torch

def enrich(queries,stream,bank,d,v,frame):
 ok,_,_=bank.quality(d);out=[]
 for q in queries:
  K=len(q['candidates']);mem=np.zeros((K,8,512),np.float32);meta=np.zeros((K,8,2),np.float32);mask=np.zeros((K,8),bool);refs={};targetok=all(bank.good.get(tuple(ref),bool(ok[ref[1]]) if ref[0]==frame else False) for ref in q['new_refs'])
  for j,c in enumerate(q['candidates']):
   hh=sorted(bank.entries.get(c['old_ID'],[]),key=lambda z:z['frame'])
   if not c['allowed'] or not targetok or len(hh)<2:continue
   assert all(z['frame']<frame for z in hh)
   for k,z in enumerate(hh):mem[j,k]=z['vector'];meta[j,k]=[z['quality'],min((frame-z['frame'])/bank.fps,10.)];mask[j,k]=True
   refs[c['old_ID']]=[(z['frame'],z['det_index']) for z in hh]
  cur=np.stack([stream.hist[q['new_ID']][0]['vector'],v[q['new_refs'][-1][1]]]).astype(np.float32);out.append(dict(memory=mem,meta=meta,mask=mask,current=cur,refs=refs))
 return out
class Adapter:
 def __init__(self,m,strength):self.m=m;self.strength=strength;self.context=[];self.index=0
 def bind(self,context):self.context=context;self.index=0
 def __call__(self,p,q):
  r=self.context[self.index];self.index+=1
  if self.strength==0:return self.m.teacher(p,q)
  args={k:torch.from_numpy(r[k])[None] for k in ['memory','meta','current','mask']};return self.m(p,q,**args,strength=self.strength)

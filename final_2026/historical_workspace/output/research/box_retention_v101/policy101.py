"""Causal GT-free output adapter. No learned/tracker states are modified."""
import numpy as np
from common101 import detkey
class Retain:
 def __init__(self,bridge):self.bridge=bridge;self.next=1000000;self.seen=set();self.alias={};self.state={};self.log=[]
 def step(self,f,baseline,neural,boxids):
  assert np.all(neural[:,1]<1000000) and np.all(boxids<1000000);lookup={detkey(r):int(r[1]) for r in neural};assert len(lookup)==len(neural);out=baseline.copy();current={int(r[1]) for r in neural};used=set()
  for i,row in enumerate(baseline):
   tid=int(boxids[i]);n=lookup.get(detkey(row));prev=self.state.get(tid)
   if n is None:
    if prev and prev['frame']==f-1 and prev['provisional']:canonical=prev['ID']
    else:canonical=self.next;self.next+=1;self.log.append(dict(frame=f,kind='new_provisional',box_chain=tid,output_ID=canonical))
    provisional=True
   else:
    if self.bridge and n not in self.seen and n not in self.alias and prev and prev['frame']==f-1 and prev['provisional']:
     self.alias[n]=prev['ID'];self.log.append(dict(frame=f,kind='bridge',box_chain=tid,neural_ID=n,output_ID=prev['ID']))
    canonical=self.alias.get(n,n);provisional=False
   assert canonical not in used,('output identity collision',f,canonical);used.add(canonical);out[i,1]=canonical;self.state[tid]=dict(frame=f,ID=canonical,provisional=provisional)
  self.seen|=current;assert np.array_equal(out[:,[0,2,3,4,5,6,7,8,9]],baseline[:,[0,2,3,4,5,6,7,8,9]]);return out

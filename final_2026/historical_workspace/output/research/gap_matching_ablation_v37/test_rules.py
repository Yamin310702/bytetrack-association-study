import common as c
c.setup();import numpy as np
from gap_tracker import Tracker

def main():
 c.verify();high=np.array([[10,10,30,60,.9]]);low=high.copy();low[:,4]=.3;v=np.ones((1,512),np.float32)/np.sqrt(512);empty=np.empty((0,5));ev=np.empty((0,512),np.float32);cases=0
 def zero(p,q):return np.zeros(p.shape[:2],np.float32),np.zeros(len(q),np.float32)
 for gap in [0,1,2,4,8]:
  for arm in ['IoU','Appearance','Learned']:
   for missed in range(11):
    t=Tracker(30,arm,zero if arm=='Learned' else None,max_low_gap=gap);t.update(high,v);t.update(high,v)
    for _ in range(missed):t.update(empty,ev)
    out=t.update(low,v);expected=missed==0 or 1<=missed<=gap;assert bool(out)==expected,(gap,arm,missed);assert not out or out[0][1]==1;assert not any(e['stage']=='birth' and e['frame']==t.frame for e in t.events);cases+=1
   t=Tracker(30,arm,zero if arm=='Learned' else None,max_low_gap=gap);t.update(high,v);t.update(high,v)
   for _ in range(gap+1):t.update(empty,ev)
   assert t.update(high,v)[0][1]==1 # High-stage reactivation unchanged beyond low gap.
   t=Tracker(30,arm,zero if arm=='Learned' else None,max_low_gap=gap);assert not t.update(low,v) and not t.tracks
   t=Tracker(30,arm,zero if arm=='Learned' else None,max_low_gap=gap);t.update(empty,ev);assert not t.update(high,v);assert not t.update(low,v) # Tentative cannot low-confirm.
   t=Tracker(30,arm,zero if arm=='Learned' else None,max_low_gap=gap);t.update(high,v);t.update(high,v)
   for _ in range(31):t.update(empty,ev)
   assert not t.update(high,v);assert t.update(high,v)[0][1]!=1
 c.save(c.OUT/'rule_tests.json',dict(gap_arm_missingframe_cases=cases,high_reactivation_unaffected=True,no_low_births=True,tentative_high_confirmation_preserved=True,lifecycle_timeout_preserved=True,all5gap_levels=True));print('RULE TESTS PASS',cases)
if __name__=='__main__':main()

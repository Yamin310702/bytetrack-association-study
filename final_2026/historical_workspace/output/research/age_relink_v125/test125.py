import common125 as c
import numpy as np
from age125 import guard,Archive
from tracker84 import Tracker
def query(sim,gap,old=10,new=20):
 pair=np.zeros((1,26),np.float32);pair[0,2]=sim
 return dict(frame=10,new_ID=new,candidates=[dict(old_ID=old,allowed=True,gap_frames=gap)],pair=pair,query=np.zeros(12,np.float32),allowed=np.array([True]))
def main():
 q=query(.88,30);a,_=guard([q],30,.05);assert a[0]['candidates'][0]['allowed']
 q=query(.88,60);a,_=guard([q],30,.05);assert not a[0]['candidates'][0]['allowed'] and q['candidates'][0]['allowed']
 q=query(.79,1);a,_=guard([q],30,.025);assert not a[0]['candidates'][0]['allowed']
 a,_=guard([query(.94,30,new=20),query(.93,30,new=21)],30,.05);assert not any(q['candidates'][0]['allowed'] for q in a)
 q=query(.9,60);a,l=guard([q],30,None);assert a[0] is q and not l
 # Passive archive evolves a COPY; never changes the live KF or outputs.
 t=Tracker(2,'IoU',max_low_gap=4);v=np.zeros((1,512),np.float32);v[0,0]=1;t.update([[0,0,10,20,.9]],v);t.events=[]
 for i in range(3):t.update([],np.empty((0,512)));t.events=[]
 arc=Archive(2,2.);old=t.tracks[0].filter.x.copy();oldP=t.tracks[0].filter.P.copy();ap,pred=arc.step_before_update(t);assert ap and np.array_equal(t.tracks[0].filter.x,old) and np.array_equal(t.tracks[0].filter.P,oldP) and ap[0]['id']==1
 t.update([],np.empty((0,512)));assert not t.tracks and arc.tracks
 ap,pred=arc.step_before_update(t);t.update([],np.empty((0,512)));ap,pred=arc.step_before_update(t);assert not ap and not pred
 r=dict(age_requirement_increases=True,absolute_similarity_floor=True,query_rivalry_rejected=True,guard_does_not_mutate_base=True,disabled_guard_exact=True,archive_KF_is_independent_copy=True,raw_source_expires_normally=True,passive_archive_expiry_verified=True)
 c.save(c.OUT/'mechanism_tests.json',r);print(r)
if __name__=='__main__':main()

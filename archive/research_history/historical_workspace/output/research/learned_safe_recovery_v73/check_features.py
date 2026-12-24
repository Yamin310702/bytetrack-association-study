import common as c
import numpy as np
from types import SimpleNamespace as S
from proposals import propose,NAMES
def fixture(a,b):
 v=np.zeros(512,np.float32);v[0]=1
 def track(tid,box,last):return S(id=tid,box=np.array(box,float),last_seen=last,confirmed=True,history=[(1,np.array(box,float),.8),(2,np.array(box,float),.8)],vector=v.copy(),filter=S(P=np.eye(8)))
 source=track(a,[0,0,10,20],2);other=track(b,[50,0,60,20],3);t=S(tracks=[source,other],gallery={a:(v,v,2),b:(v,v,2)},frame=3,fps=30);d=np.array([[1,1,11,21,.4]]);vec=v[None];pred={a:source.box.copy(),b:other.box.copy()};fn=lambda p,q:(np.zeros(p.shape[:2],np.float32),np.zeros(len(q),np.float32));return propose(t,pred,d,vec,{b},set(),[[3,b,50,0,60,20,.8]],fn)
def main():
 a=fixture(1,2);b=fixture(1001,2002);assert len(a)==len(b)==1 and np.array_equal(a[0]['features'],b[0]['features']);assert len(NAMES)==30 and not any('GT' in s or 'track_id' in s for s in NAMES);assert a[0]['features'][22]>.99 and a[0]['features'][23]>.99
 c.save(c.OUT/'feature_tests.json',dict(raw_ID_permutation_invariant=True,only30_past_current_features=True,matched_track_appearance_context_present=True));print('FEATURE TESTS PASSED')
if __name__=='__main__':main()

import common as c
import unittest,numpy as np
from relink_tracker import Tracker
from eligibility import candidate_mask
from kalman import KalmanFilter
from types import SimpleNamespace
class Tests(unittest.TestCase):
 def fixture(self):
  box=np.array([0.,0.,20.,40.]);t=SimpleNamespace(id=1,box=box,filter=KalmanFilter(box));v=np.ones((1,512),np.float32)/np.sqrt(512);return t,np.array([[0,0,20,40,.3]],float),v,{1:(v[0],v[0],1)}
 def test_valid_candidate(self):
  t,d,v,g=self.fixture();self.assertTrue(candidate_mask([t],[0],d,v,g,[])[0,0])
 def test_far_candidate_rejected(self):
  t,d,v,g=self.fixture();d[0,:4]+=1000;self.assertFalse(candidate_mask([t],[0],d,v,g,[])[0,0])
 def test_other_appearance_rejected(self):
  t,d,v,g=self.fixture();self.assertFalse(candidate_mask([t],[0],d,-v,g,[])[0,0])
 def test_duplicate_output_rejected(self):
  t,d,v,g=self.fixture();self.assertFalse(candidate_mask([t],[0],d,v,g,[[2,99,0,0,20,40,.9]])[0,0])
 def test_missing_gallery_rejected(self):
  t,d,v,g=self.fixture();self.assertFalse(candidate_mask([t],[0],d,v,{},[])[0,0])
 def tracker_fixture(self):
  fn=lambda p,q:(np.ones(p.shape[:-1],np.float32)*2,np.zeros(len(q),np.float32));v=np.ones((1,512),np.float32)/np.sqrt(512);return fn,v
 def test_off_exact(self):
  original=c.module('v64_test_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;fn,v=self.tracker_fixture();a=Tracker(30,'Learned',fn,max_low_gap=4);b=original(30,'Learned',fn,max_low_gap=4)
  for score in [.9,.9,None,.2,None,None,.8]:
   d=np.array([[0,0,20,40,score]]) if score is not None else np.empty((0,5));vv=v if len(d) else np.empty((0,512));self.assertEqual(np.asarray(a.update(d,vv)).tobytes(),np.asarray(b.update(d,vv)).tobytes())
 def test_gap5_relinks_same_id_and_no_backfill(self):
  fn,v=self.tracker_fixture();a=Tracker(30,'Learned',fn,max_low_gap=4,relink_enabled=True)
  for frame in range(1,9):
   score=.9 if frame<=2 else .3 if frame==8 else None;d=np.array([[0,0,20,40,score]]) if score is not None else np.empty((0,5));o=a.update(d,v if len(d) else np.empty((0,512)))
   if 3<=frame<8:self.assertEqual(o,[])
  self.assertEqual(o[0][:2],[8,1]);self.assertEqual(a.events[-1]['stage'],'relink');self.assertEqual(a.events[-1]['elapsed'],6)
 def test_low_box_cannot_birth(self):
  fn,v=self.tracker_fixture();a=Tracker(30,'Learned',fn,relink_enabled=True);self.assertEqual(a.update([[0,0,20,40,.3]],v),[]);self.assertEqual(a.tracks,[])
 def test_negative_new_head_abstains(self):
  fn,v=self.tracker_fixture();deny=lambda p,q:(np.full(p.shape[:-1],-10,np.float32),np.zeros(len(q),np.float32));a=Tracker(30,'Learned',fn,max_low_gap=4,relink_enabled=True,relink_scorer=deny)
  for f in range(1,9):
   score=.9 if f<=2 else .3 if f==8 else None;d=np.array([[0,0,20,40,score]]) if score is not None else np.empty((0,5));o=a.update(d,v if len(d) else np.empty((0,512)))
  self.assertEqual(o,[])
if __name__=='__main__':unittest.main()

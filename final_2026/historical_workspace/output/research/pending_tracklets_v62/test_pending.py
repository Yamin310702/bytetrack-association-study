import common as c
import unittest,numpy as np
from pending_tracker import Tracker
def fn(p,q):return np.zeros(p.shape[:-1],np.float32),np.zeros(len(q),np.float32)
def step(t,score=None,n=1):
 d=np.array([[0,0,20,40,score]]*n,float) if score is not None else np.empty((0,5));v=np.tile(np.ones(512,np.float32)/np.sqrt(512),(len(d),1));return t.update(d,v)
class Tests(unittest.TestCase):
 def tracker(self,mode):return Tracker(30,'Learned',fn,max_low_gap=4,pending_mode=mode)
 def test_low3_waits_and_outputs_current_only(self):
  t=self.tracker('low_tracklet3');self.assertEqual(step(t,.35),[]);self.assertEqual(step(t,.35),[]);r=step(t,.35);self.assertEqual(len(r),1);self.assertEqual(r[0][0],3);self.assertEqual(t.pending.stats['promotion'],1);self.assertEqual(len(t.tracks),1)
 def test_low5_waits_five(self):
  t=self.tracker('low_tracklet5')
  for _ in range(4):self.assertEqual(step(t,.35),[])
  self.assertEqual(len(step(t,.35)),1)
 def test_single_low_never_output(self):
  t=self.tracker('low_tracklet3');self.assertEqual(step(t,.35),[]);self.assertEqual(step(t),[]);self.assertEqual(t.shadow_count if hasattr(t,'shadow_count') else len(t.pending.shadow),0)
 def test_missing_frame_resets_streak(self):
  t=self.tracker('low_tracklet3');step(t,.35);step(t,.35);step(t);self.assertEqual(step(t,.35),[]);self.assertEqual(step(t,.35),[]);self.assertEqual(len(step(t,.35)),1)
 def test_adopts_high_tentative_and_keeps_ID(self):
  t=self.tracker('tentative3');step(t);step(t,.8);tid=t.tracks[0].id;self.assertEqual(step(t,.35),[]);r=step(t,.35);self.assertEqual(len(r),1);self.assertEqual(r[0][1],tid);self.assertEqual(t.gallery[tid][2],2)
 def test_tentative_mode_no_low_starts(self):
  t=self.tracker('tentative3')
  for _ in range(5):self.assertEqual(step(t,.35),[])
  self.assertEqual(t.pending.shadow,{})
 def test_confirmed_track_has_first_priority(self):
  t=self.tracker('low_tracklet3');step(t,.8);r=step(t,.35);self.assertEqual(len(r),1);self.assertEqual(r[0][1],1);self.assertEqual(t.pending.shadow,{})
 def test_low_quality_streak_not_promoted(self):
  t=self.tracker('low_tracklet3')
  for _ in range(6):self.assertEqual(step(t,.15),[])
 def test_unready_high_not_reserved_from_normal_birth(self):
  t=self.tracker('low_tracklet5');step(t,.35);self.assertEqual(step(t,.8),[]);self.assertEqual(len(t.tracks),1);self.assertFalse(t.tracks[0].confirmed)
 def test_off_mode_exact(self):
  original=c.module('v62_test_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;b=original(30,'Learned',fn,max_low_gap=4);a=self.tracker('off')
  for score in [.8,.2,None,.3,.9]:
   aa=np.asarray(step(a,score));bb=np.asarray(step(b,score));self.assertEqual(aa.tobytes(),bb.tobytes())
if __name__=='__main__':unittest.main()

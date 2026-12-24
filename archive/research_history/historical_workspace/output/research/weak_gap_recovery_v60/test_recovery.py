import common as c
import unittest,numpy as np
from recovery_tracker import Tracker
def fn(p,q):return np.zeros(p.shape[:-1],np.float32),np.zeros(len(q),np.float32)
def boxes(score,n=1):return np.array([[0,0,20,40,score]]*n,float)
def vec(n):return np.tile(np.ones(512,np.float32)/np.sqrt(512),(n,1))
def step(t,d):return t.update(d,vec(len(d)))
EMPTY=np.empty((0,5),float)
class Tests(unittest.TestCase):
 def tracker(self,mode='raw'):return Tracker(30,'Learned',fn,max_low_gap=4,weak_mode=mode)
 def test_weak_no_birth(self):
  t=self.tracker();self.assertEqual(step(t,boxes(.09)),[]);self.assertEqual(t.tracks,[])
 def test_weak_no_tentative_confirmation(self):
  t=self.tracker();step(t,EMPTY);step(t,boxes(.9));self.assertFalse(t.tracks[0].confirmed);self.assertEqual(step(t,boxes(.09)),[]);self.assertEqual(t.tracks,[])
 def test_only_exact_one_missed_frame(self):
  for missing in [0,1,2]:
   t=self.tracker();step(t,boxes(.9))
   for _ in range(missing):step(t,EMPTY)
   out=step(t,boxes(.09));self.assertEqual(bool(out),missing==1)
 def test_safe_accept_and_no_gallery_update(self):
  t=self.tracker('safe');step(t,boxes(.9));step(t,EMPTY);self.assertTrue(step(t,boxes(.09)));self.assertEqual(t.gallery[1][2],1);self.assertEqual(t.events[-1]['stage'],'weak_recovery')
 def test_safe_reject_row_rival_tie(self):
  t=self.tracker('safe');step(t,boxes(.9));step(t,EMPTY);self.assertEqual(step(t,boxes(.09,2)),[])
 def test_safe_reject_column_track_tie(self):
  t=self.tracker('safe');step(t,boxes(.9,2));step(t,EMPTY);self.assertEqual(step(t,boxes(.09)),[])
 def test_off_ignores_weak_and_normal_matching_remains(self):
  t=self.tracker('off');step(t,boxes(.9));step(t,EMPTY);self.assertEqual(step(t,boxes(.09)),[]);self.assertTrue(step(t,boxes(.2)))
 def test_chain_only_after_weak_recovery(self):
  t=self.tracker('safe_chain');step(t,boxes(.9));self.assertEqual(step(t,boxes(.09)),[]);self.assertTrue(step(t,boxes(.09)));self.assertTrue(step(t,boxes(.09)));self.assertEqual(t.gallery[1][2],1)
 def test_normal_match_clears_chain_privilege(self):
  t=self.tracker('safe_chain');step(t,boxes(.9));step(t,EMPTY);self.assertTrue(step(t,boxes(.09)));self.assertTrue(step(t,boxes(.2)));self.assertEqual(step(t,boxes(.09)),[])
if __name__=='__main__':unittest.main()

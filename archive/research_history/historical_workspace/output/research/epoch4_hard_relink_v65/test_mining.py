import common as c
import unittest,numpy as np
from mining import anchor,targets,mining_mask
from eligibility import candidate_mask
from kalman import KalmanFilter
from types import SimpleNamespace
class Tests(unittest.TestCase):
 def test_unknown_is_not_negative(self):
  self.assertIsNone(targets(7,[9,None],{7,9}));np.testing.assert_array_equal(targets(7,[7,None,9],{7,9}),[1,-1,0])
 def test_known_only_no_match(self):np.testing.assert_array_equal(targets(7,[9,10],{7,9,10}),[0,0])
 def test_absent_GT_is_not_no_match(self):self.assertIsNone(targets(7,[9],{9}))
 def fixture(self):return dict(history=[(1,np.zeros(4),.9),(2,np.ones(4),.8),(3,np.ones(4)*2,.2)],gallery_frame=2,gallery_box=np.ones(4))
 def test_historical_requires_two_high_and_gallery(self):
  s=self.fixture();r=anchor(s,lambda f,b:7 if f<=2 else None);self.assertIsNone(r['strict']);self.assertEqual(r['historical'],7)
 def test_contaminated_gallery_rejected(self):
  s=self.fixture();r=anchor(s,lambda f,b:7 if f==1 else 9);self.assertIsNone(r['historical']);self.assertEqual(r['strict'],9)
 def test_single_high_cannot_define_history(self):
  s=self.fixture();s['history'][0]=(1,np.zeros(4),.3);self.assertIsNone(anchor(s,lambda f,b:7)['historical'])
 def test_mining_superset_and_duplicate_veto(self):
  b=np.array([0.,0,20,40]);t=SimpleNamespace(id=1,box=b,filter=KalmanFilter(b));v=np.ones((2,512),np.float32)/np.sqrt(512);d=np.array([[0,0,20,40,.2],[2,1,22,41,.2]],float);g={1:(v[0],v[0],1)};a=candidate_mask([t],[0,1],d,v,g,[]);m=mining_mask([t],[0,1],d,v,g,[]);self.assertTrue((~a|m).all());self.assertFalse(mining_mask([t],[0,1],d,v,g,[[3,9,*b,.8]]).any())
if __name__=='__main__':unittest.main()

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'modular_bytetrack'))
import unittest
from types import SimpleNamespace
import numpy as np
from kalman import KalmanFilter
from gate import expand_gate
class Tests(unittest.TestCase):
 def test_scope_preservation_and_appearance(self):
  k=KalmanFilter([0,0,10,20]);k.predict();t=SimpleNamespace(id=1,last_seen=1,filter=k)
  d=np.array([[1,0,11,20,.7],[1000,0,1010,20,.7]])
  v=np.zeros((2,512));v[:,0]=1;g={1:(v[0],v[0],1)};original=np.array([[False,True]])
  a,s=expand_gate(original,[t],[0,1],d,v,g,2,'motion_appearance');np.testing.assert_array_equal(a,original)
  a,s=expand_gate(original,[t],[0,1],d,v,g,3,'motion_appearance');np.testing.assert_array_equal(a,[[True,True]]);self.assertEqual(s['added_edges'],1)
  bad=v.copy();bad[:,0]=-1
  a,s=expand_gate(original,[t],[0,1],d,bad,g,3,'motion_appearance');np.testing.assert_array_equal(a,original)
  a,s=expand_gate(original,[t],[0,1],d,bad,{},3,'motion');np.testing.assert_array_equal(a,[[True,True]])
 def test_unknown_features_do_not_expand(self):
  k=KalmanFilter([0,0,10,20]);k.predict();t=SimpleNamespace(id=1,last_seen=1,filter=k)
  d=np.array([[0,0,10,20,.7]]);v=np.zeros((1,512))
  a,_=expand_gate(np.array([[False]]),[t],[0],d,v,{},3,'motion_appearance');self.assertFalse(a[0,0])
if __name__=='__main__':unittest.main()

import unittest,numpy as np,torch
from logic import labels_from_owners,orders,fingerprint,hard_kind
class Tests(unittest.TestCase):
 def test_unknowns_never_prove_no_match(self):
  self.assertIsNone(labels_from_owners([2],[2,None],1));self.assertIsNone(labels_from_owners([2],[2,1],1));self.assertIsNone(labels_from_owners([None],[None],1));np.testing.assert_array_equal(labels_from_owners([1,None,2],[1,None,2],1),[1,-1,0]);np.testing.assert_array_equal(labels_from_owners([2,3],[2,3],1),[0,0])
 def test_paired_budget_and_repeat_cap(self):
  for n,h in [(15023,3),(15023,500),(100,0)]:
   for epoch in range(1,11):
    a,b=orders(n,h,8,epoch);self.assertEqual(len(a),len(b));mask=b>=n;self.assertEqual(int(mask.sum()),min(n//10,4*h));self.assertTrue(torch.equal(a[~mask],b[~mask]));self.assertEqual(int(torch.unique(a).numel()),n)
 def test_actual_wrong_person_and_context_dedup(self):
  self.assertEqual(hard_kind(np.array([1,0]),2,1,True),'wrong_person');self.assertEqual(hard_kind(np.array([0]),2,1,True),'no_match');self.assertIsNone(hard_kind(np.array([1]),1,1,True))
  p=np.zeros((1,18),np.float32);q=np.zeros(9,np.float32);y=np.ones(1,np.int8);a=fingerprint('scene',[5,8,1,0,0],p,q,y);b=fingerprint('scene',[5,99,1,0,0],p,q,y);self.assertEqual(a,b)
if __name__=='__main__':unittest.main()

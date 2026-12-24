import unittest,torch
from train import sample_extras
class PairedSampling(unittest.TestCase):
 def test_identical_pools_are_identical_interventions(self):
  for seed in [1,7,19]:
   c,s,h=sample_extras(100,7,7,28,4,torch.Generator().manual_seed(seed));self.assertTrue(torch.equal(s,h));self.assertEqual(len(c),28)
 def test_retained_strict_contexts_covered_and_hard_budget_matched(self):
  c,s,h=sample_extras(100,7,19,28,4,torch.Generator().manual_seed(7));self.assertEqual(len(c),len(s));self.assertEqual(len(h),len(s));self.assertTrue(torch.equal(torch.bincount(s-100,minlength=7),torch.full((7,),4)));self.assertTrue(((h>=100)&(h<119)).all())
if __name__=='__main__':unittest.main()

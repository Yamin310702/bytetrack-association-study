import unittest
import numpy as np
from logic import classify,eligible,align,iou,gap_bucket
class AuditTests(unittest.TestCase):
 def row(self,**kw):
  d=dict(correct_source_output=False,cached_support_count=1,clean_support_count=1,source_tie=False,source_track=7,source_clean=True,source_live=True,source_confirmed=True,eligible_candidate_count=1,gate_passing_count=1,actual_target_edges=1,feature_valid_target_edges=1,max_actual_target_reward=.5,source_selected_det=None,source_selected_owner=None,gt_id=99,selected_reward=None,target_consumed=False);d.update(kw);return d
 def test_gate_and_scope_are_distinct(self):
  self.assertEqual(classify(self.row(gate_passing_count=0)),'iou_gate_excludes_clean_target')
  self.assertEqual(classify(self.row(eligible_candidate_count=0,gate_passing_count=0)),'low_gap_scope_excludes_source')
  self.assertTrue(eligible(.2,4));self.assertFalse(eligible(.2,5));self.assertTrue(eligible(.8,15));self.assertFalse(eligible(.8,15,live=False))
 def test_observer_stage_preemption(self):
  self.assertEqual(classify(self.row(actual_target_edges=0,source_selected_det=2)),'source_consumed_before_target_stage')
  self.assertEqual(classify(self.row(actual_target_edges=0,target_consumed=True)),'target_consumed_before_source_stage')
 def test_score_ranking_and_assignment(self):
  self.assertEqual(classify(self.row(max_actual_target_reward=0)),'nonpositive_target_reward')
  self.assertEqual(classify(self.row(source_selected_det=2,source_selected_owner=88,selected_reward=.9)),'ranking_prefers_other_GT')
  self.assertEqual(classify(self.row(source_selected_det=2,source_selected_owner=88,selected_reward=.2)),'assignment_competition_other_GT')
  self.assertEqual(classify(self.row()),'assignment_competition_unmatched')
 def test_unknowns_never_blame_gate(self):
  self.assertEqual(classify(self.row(clean_support_count=0,gate_passing_count=0)),'cached_support_ownership_unknown')
  self.assertEqual(classify(self.row(source_clean=False,gate_passing_count=0)),'source_identity_uncertain_or_drifted')
  self.assertEqual(classify(self.row(source_tie=True,source_track=None)),'multiple_latest_source_tracks')
 def test_source_expiry_precedes_gate(self):self.assertEqual(classify(self.row(source_live=False,gate_passing_count=0)),'source_expired_or_absent')
 def test_alignment_is_one_to_one(self):
  g=np.array([[0,0,10,10],[1,0,11,10]]);d=np.array([[0,0,10,10]])
  r=align(g,d);self.assertEqual(len(r),1);self.assertEqual(len(set(r.values())),1)
  self.assertEqual(align(g,np.empty((0,4))),{});self.assertEqual(iou([[0,0,10,10]],[[0,0,10,10]])[0,0],1)
 def test_missing_gap_definition(self):self.assertEqual(105-100-1,4);self.assertEqual(gap_bucket(4),'2-4');self.assertEqual(gap_bucket(0),'0')
if __name__=='__main__':unittest.main()

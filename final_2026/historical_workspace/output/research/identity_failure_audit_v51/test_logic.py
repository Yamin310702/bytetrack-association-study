import unittest
from logic import transitions,classify,origin
class Tests(unittest.TestCase):
 def test_CLEAR_switch_after_gap(self):
  r=[dict(frame=1,gt_id=8,track_id=2,IDSW='False'),dict(frame=2,gt_id=9,track_id=4,IDSW='False'),dict(frame=7,gt_id=8,track_id=4,IDSW='True')];e=transitions(r)[0];self.assertEqual(e['old_track'],2);self.assertEqual(e['unmatched_gap'],5);self.assertEqual(e['prior_new_track_GT'],9);self.assertEqual(origin(e,1),'existing_track_from_other_GT')
 def test_bad_archived_flag_detected(self):
  with self.assertRaises(AssertionError):transitions([dict(frame=1,gt_id=8,track_id=2,IDSW='True')])
 def test_gate_vs_reward_vs_competition(self):
  q=dict(GT_present=True,old_outputs_correct_owner=False,cached_support=1,clean_support=1,old_source_clean=True,old_retained=True,old_confirmed=True,eligible_target_count=1,potential_gate_pass_count=1,actual_target_edges=1,max_target_reward=-.1,old_selected_det=None,old_selected_owner=None,gt_id=1,old_selected_reward=None,target_taken_by_other=False)
  self.assertEqual(classify(q),'target_score_veto');q['max_target_reward']=.4;self.assertEqual(classify(q),'positive_target_global_competition');q['potential_gate_pass_count']=0;self.assertEqual(classify(q),'candidate_gate_exclusion');q['old_source_clean']=False;self.assertEqual(classify(q),'old_source_ownership_uncertain')
 def test_rebirth_not_raw_id_comparison_across_models(self):
  e=dict(gt_id=5,prior_new_track_GT=None,previous_match_frame=10);self.assertEqual(origin(e,11),'new_track_created_after_previous_match');self.assertEqual(origin(e,3),'older_track_reassociation')
if __name__=='__main__':unittest.main()

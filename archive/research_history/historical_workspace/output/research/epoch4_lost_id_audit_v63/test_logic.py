import unittest
import numpy as np
from logic import prior_sources,evidence,source_status,gap_bucket
class Tests(unittest.TestCase):
    def test_past_only(self):
        with self.assertRaises(AssertionError):prior_sources(7,{7:{3:5}},{3:dict(frame=5,gt_id=7)},5)
    def test_latest_id_not_smallest_id(self):
        s=prior_sources(7,{7:{1:2,8:4}},{1:dict(frame=3,gt_id=9),8:dict(frame=4,gt_id=7)},5)
        self.assertEqual([x['track_id'] for x in s],[8,1]);self.assertTrue(s[1]['last_native_match_is_other_person'])
    def test_no_source_not_expired(self):self.assertEqual(prior_sources(7,{}, {},5),[])
    def test_conflict_not_recoverable(self):
        s=dict(track_id=1,last_native_match_is_other_person=True)
        self.assertEqual(source_status(s,dict(state='lost'),{1}),'last_matched_other_person')
    def test_lost_and_expiry_distinct(self):
        s=dict(track_id=1,last_native_match_is_other_person=False)
        self.assertEqual(source_status(s,dict(state='lost'),{1}),'retained_lost');self.assertEqual(source_status(s,dict(state='lost'),set()),'expired_or_removed')
    def test_strict_needs_both_recent_and_gallery(self):
        s=dict(history=[(1,np.zeros(4),.8),(2,np.ones(4),.3)],gallery_frame=1,gallery_box=np.zeros(4))
        self.assertEqual(evidence(7,s,lambda f,b:7)['source_evidence'],'strict_same_person')
        self.assertEqual(evidence(7,s,lambda f,b:None)['source_evidence'],'uncertain_owner')
        self.assertEqual(evidence(7,s,lambda f,b:7 if f==2 else 9)['source_evidence'],'conflicting_owner')
    def test_gap_clock(self):
        self.assertEqual([gap_bucket(n) for n in [0,1,2,4,5,15,16,30,31,None]],['0','1','2–4','2–4','5–15','5–15','16–30','16–30','31+','no_prior_match'])
if __name__=='__main__':unittest.main()

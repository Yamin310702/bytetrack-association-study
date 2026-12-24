import common as c
import unittest,numpy as np
from trace_tracker import Tracker
from classify import route,detection_disposition
from prepare_gt import xyxy
class Tests(unittest.TestCase):
 def test_native_xywh_conversion_preserves_original(self):
  x=np.array([[1055.,370.,125.,375.]]);y=xyxy(x);np.testing.assert_array_equal(y,[[1055,370,1180,745]]);np.testing.assert_array_equal(x,[[1055,370,125,375]])
 def test_trace_nonmutating_toy_lifecycle(self):
  original=c.module('v61_test_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;fn=lambda p,q:(np.zeros(p.shape[:-1],np.float32),np.zeros(len(q),np.float32));a=Tracker(30,'Learned',fn,max_low_gap=4);b=original(30,'Learned',fn,max_low_gap=4);v=np.ones((1,512),np.float32)/np.sqrt(512)
  for score in [.9,.3,None,.2,None,None,.9]:
   d=np.array([[0,0,20,40,score]],float) if score is not None else np.empty((0,5));vv=v if len(d) else np.empty((0,512),np.float32);aa=np.asarray(a.update(d,vv));bb=np.asarray(b.update(d,vv));self.assertEqual(aa.tobytes(),bb.tobytes());self.assertEqual(len(a.trace_stages),4)
 def fixture(self,w=-1.,allowed=True,learned=True,pairs=None):
  t=dict(id=1,last_seen=1,box=np.array([0,0,20,40]),confirmed=True);s=dict(stage='low',pool=[1],indices=[0],minimum=.5,overlap=np.array([[.8]]),allowed=np.array([[allowed]]),pairs=pairs or [],modelmask=np.array([[learned]]),reward=np.array([[w]]),prior=np.array([[.1]]),pair_correction=np.array([[0.]]),no_match=np.array([1.1]),cosine=np.array([[.9]]));return t,s
 def test_allowed_edge_negative_is_score_not_gate(self):
  t,s=self.fixture();r=route(t,0,.2,2,[s],[],{1:t['box']});self.assertEqual(r['category'],'learned_nonpositive_reward')
 def test_failed_iou_is_gate_not_network(self):
  t,s=self.fixture(allowed=False);r=route(t,0,.2,2,[s],[],{1:t['box']});self.assertEqual(r['category'],'matching_IoU_gate')
 def test_fallback_not_mislabeled_MLP(self):
  t,s=self.fixture(w=0.,learned=False);r=route(t,0,.2,2,[s],[],{1:t['box']});self.assertEqual(r['category'],'geometry_fallback_nonpositive_reward')
 def test_long_low_gap_is_scope(self):
  t,s=self.fixture();s['stage']='recovery';s['pool']=[];r=route(t,0,.2,7,[s],[],{1:t['box']});self.assertEqual(r['category'],'low_score_gap_scope_exceeded')
 def test_positive_competition_is_not_no_match(self):
  t,s=self.fixture(w=.5,pairs=[(0,1)]);s['indices']=[0,1];r=route(t,0,.2,2,[s],[],{1:t['box']});self.assertEqual(r['category'],'positive_edge_assignment_competition')
 def test_detection_empty_pool_is_not_score_rejection(self):
  r=detection_disposition(0,[dict(stage='low',pool=[],indices=[0])],[],set());self.assertEqual(r['category'],'no_eligible_track_rows')
 def test_detection_gate_pass_negative_is_score_rejection(self):
  t,s=self.fixture();r=detection_disposition(0,[s],[],set());self.assertEqual(r['category'],'all_allowed_edges_nonpositive')
if __name__=='__main__':unittest.main()

import boot as b
import numpy as np,cv2,torch
from registration import prepare,estimate,accepted_delta
from tracker import Tracker
def main():
 cv2.setNumThreads(1);rng=np.random.default_rng(80);a=rng.integers(0,256,(260,360,3),np.uint8);A=np.array([[1.,0.,7.],[0.,1.,4.]]);z=cv2.warpAffine(a,A,(360,260));empty=np.zeros((0,5));r=estimate(prepare(a,empty),prepare(z,empty));assert r['valid'] and np.linalg.norm(np.array([r['dx'],r['dy']])-[7,4])<.15;assert np.array_equal(accepted_delta({**r,'valid':False},.5),[0.,0.]);assert np.array_equal(accepted_delta({**r,'inlier_fraction':.6},.7),[0.,0.]);assert np.any(accepted_delta({**r,'inlier_fraction':.6},.5))
 t=Tracker(30,'IoU');v=np.eye(1,512,0,dtype=np.float32);box=np.array([30.,30.,70.,130.])
 for f in range(1,12):
  t.camera_delta=np.array([7.,0.]) if f>1 else np.zeros(2);d=np.r_[box+np.tile([7*(f-1),0],2),.9][None];out=t.update(d,v);assert len(out)==1 and out[0][1]==1
 assert np.linalg.norm(t.tracks[0].filter.x[4:6])<1e-10
 Original=b.module('v80_original_tracker_test',b.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;one=Tracker(30,'IoU');two=Original(30,'IoU')
 for f in range(1,12):
  d=np.r_[box+np.tile([f,0],2),.9][None];aa=np.asarray(one.update(d,v));bb=np.asarray(two.update(d,v));assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes()
 b.save(b.OUT/'logic_tests.json',dict(synthetic_translation_recovered=True,invalid_registration_identity=True,quality_thresholds_only_two=True,no_camera_velocity_double_count_on_stationary_object=True,identity_compensation_original_output_exact=True));print('LOGIC TESTS PASSED',flush=True)
if __name__=='__main__':main()

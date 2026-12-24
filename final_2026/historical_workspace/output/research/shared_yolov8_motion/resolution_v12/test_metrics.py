"""Direct detector AP/geometry sanity cases in compatible metric runtime."""
from detector_metrics import confidence_flags,ap_from_flags,coverage_pairs
from box_metrics import iou
from native_metrics import save,OUT
import numpy as np

def main():
    o=iou([[0,0,10,10]],[[0,0,10,10]]);np.testing.assert_array_equal(o,[[1.]])
    a=ap_from_flags(confidence_flags(o,np.array([.9])),np.array([.9]),1);assert all(abs(x-1)<1e-12 for x in a)
    o=np.array([[0.,1.]]);s=np.array([.9,.8]);a=ap_from_flags(confidence_flags(o,s),s,1);assert all(abs(x-.5)<1e-12 for x in a)
    o=np.array([[1.,1.]]);a=ap_from_flags(confidence_flags(o,s),s,1);assert all(abs(x-1)<1e-12 for x in a)
    assert len(coverage_pairs(o))==1
    biga=np.tile([0.,0.,10.,10.],(100,1));bigb=np.tile([0.,0.,10.,10.],(600,1));aa=biga.copy();bb=bigb.copy();v=iou(biga,bigb)
    assert np.array_equal(aa,biga) and np.array_equal(bb,bigb) and np.all(v==1)
    save(OUT/'AP_geometry_tests.json',dict(perfect_AP1=True,highest_score_false_positive_AP_half=True,duplicate_after_full_recall_AP1=True,
        one_to_one_coverage_verified=True,large_array_IoU_inputs_unchanged=True,custom_AP_definition_verified=True))
    print('PASS: custom AP perfect/wrong-first/duplicate cases;large geometry and one-to-one checks.')
if __name__=='__main__':main()

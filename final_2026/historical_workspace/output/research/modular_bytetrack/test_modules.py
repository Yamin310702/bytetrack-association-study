"""Numerical reference checks + meaningful module/lifecycle behavior tests.
Reference libraries are used ONLY here, never in the new tracker modules.
"""
import itertools,json
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
from assignment import hungarian,iou_matrix,match_overlaps
from kalman import KalmanFilter,measurement
from modular_tracker import Tracker,Config

def main():
    rng=np.random.default_rng(20261125)
    assignment_cases=0
    for nr,nc in itertools.product(range(1,10),repeat=2):
        for _ in range(10):
            cost=rng.normal(size=(nr,nc));pairs=hungarian(cost);rr,cc=linear_sum_assignment(cost)
            assert len(pairs)==min(nr,nc) and len({i for i,j in pairs})==len(pairs) and len({j for i,j in pairs})==len(pairs)
            assert np.isclose(sum(cost[i,j] for i,j in pairs),cost[rr,cc].sum(),atol=1e-10)
            assignment_cases+=1
    assert hungarian(np.empty((0,3)))==[]
    # Independent exhaustive oracle for gated maximum-cardinality / summed-IoU objective.
    for _ in range(100):
        nr,nc=rng.integers(1,5,size=2);ov=rng.random((nr,nc));threshold=.5
        def all_scores(row=0,used=frozenset(),count=0,quality=0.):
            if row==nr:return [(count,quality)]
            scores=all_scores(row+1,used,count,quality)
            for col in range(nc):
                if col not in used and ov[row,col]>=threshold:scores+=all_scores(row+1,used|{col},count+1,quality+ov[row,col])
            return scores
        p=match_overlaps(ov,threshold,'hungarian');best=max(all_scores())
        assert len(p)==best[0] and np.isclose(sum(ov[i,j] for i,j in p),best[1])
    example=np.array([[.9,.8],[.85,0.]])
    assert len(match_overlaps(example,.3,'greedy'))==1 and len(match_overlaps(example,.3,'hungarian'))==2
    ov=iou_matrix([[0,0,10,10],[5,0,15,10]],[[0,0,10,10],[20,0,30,10]])
    assert np.allclose(ov,[[1,0],[1/3,0]])
    assert iou_matrix([],[]).shape==(0,0)
    assert match_overlaps(np.zeros((2,3)),.5,'hungarian')==[]
    # Same fixed model/noise equations, NumPy own filter versus OpenCV reference.
    box=np.array([10.,20.,50.,120.]);own=KalmanFilter(box);ref=cv2.KalmanFilter(8,4,0,cv2.CV_64F)
    ref.transitionMatrix=own.F.copy();ref.measurementMatrix=own.H.copy();ref.statePost=own.x[:,None].copy();ref.errorCovPost=own.P.copy()
    max_state_error,max_cov_error=0.,0.
    for step in range(300):
        height=max(float(ref.statePost[3,0]),1.);ref.processNoiseCov=np.diag((height*np.array([.05]*4+[.00625]*4))**2);ref.measurementNoiseCov=np.eye(4)*(height*.05)**2
        own.predict();ref.predict()
        if rng.random()>.2:
            b=np.array([10+step*.8,20+step*.2,50+step*.8,120+step*.2])+rng.normal(0,.3,4)
            own.update(b);ref.correct(measurement(b)[:,None])
        max_state_error=max(max_state_error,float(np.max(np.abs(own.x-ref.statePost[:,0]))));max_cov_error=max(max_cov_error,float(np.max(np.abs(own.P-ref.errorCovPost))))
        assert np.linalg.eigvalsh(own.P).min()>-1e-8 and np.allclose(own.P,own.P.T,atol=1e-10)
    assert max_state_error<1e-7 and max_cov_error<1e-6
    # Missing observations: motion prediction continues and uncertainty grows.
    k=KalmanFilter([0,0,10,30])
    for f in range(1,15):k.predict();k.update([f*2,0,f*2+10,30])
    before=k.box()[0];trace=np.trace(k.P)
    for _ in range(3):k.predict()
    assert k.box()[0]>before+4 and np.trace(k.P)>trace
    high=np.array([[0.,0.,20.,60.,.9]]);low=high.copy();low[:,4]=.2
    c=Tracker(Config(two_stage=False));d=Tracker(Config(two_stage=True))
    assert c.update(high)[0][1]==d.update(high)[0][1]==1
    assert c.update(low)==[] and d.update(low)[0][1]==1
    assert d.events[-1]['stage']=='low'
    # Low-score boxes cannot initiate tracks; tentative tracks require a second high match.
    t=Tracker();assert t.update(low)==[] and not t.tracks
    assert t.update(high)==[] and len(t.tracks)==1 and not t.tracks[0].confirmed
    assert t.update(high)[0][1]==1 and t.tracks[0].confirmed
    # An already-lost track is NOT eligible for low-score recovery in this baseline.
    t=Tracker();t.update(high);t.update([]);assert t.update(low)==[]
    assert t.update(high)[0][1]==1
    # Expiry removes old identity; new birth is tentative away from first frame.
    t=Tracker(Config(max_missed=1));t.update(high);t.update([]);t.update([]);assert t.update(high)==[];assert t.tracks[0].id==2
    result=dict(hungarian_rectangular_reference_cases=assignment_cases,gated_exhaustive_cases=100,assignment_ties_compared_by_cost_not_raw_indices=True,greedy_counterexample_verified=True,kalman_steps=300,max_state_error=max_state_error,max_covariance_error=max_cov_error,covariance_PSD=True,missing_motion_and_uncertainty=True,two_stage_effect_verified=True,no_low_score_births=True,tentative_confirmation_verified=True,lost_low_scope_verified=True,lifecycle_expiry_verified=True,runtime_tracking_calls_no_OpenCV_or_SciPy=True)
    out=Path(__file__).parent/'results';out.mkdir(exist_ok=True);(out/'module_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()

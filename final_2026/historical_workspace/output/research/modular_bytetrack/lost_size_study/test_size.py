"""Verify state isolation, scope and real identity behavior in controlled streams."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'ambiguity_recovery'))
from matching_geometry import hold_observed_size
from size_tracker import Tracker,Config
from recovery_tracker import Tracker as Prior,Config as PriorConfig


def main():
    pred=np.array([-5.,0.,5.,2.]);last=np.array([-20.,-30.,20.,30.])
    pc,lc=pred.copy(),last.copy()
    assert np.allclose(hold_observed_size(pred,last),[-20,-29,20,31])
    assert np.array_equal(pred,pc) and np.array_equal(last,lc)
    high=[[100.,100.,140.,220.,.9]];low=[[100.,100.,140.,220.,.2]]
    for observations,stage in [(high,'high'),(low,'recovery')]:
        base=Tracker(Config(low_recovery_gap=1))
        fixed=Tracker(Config(low_recovery_gap=1,hold_lost_size=True))
        for t in [base,fixed]:
            assert t.update(high)[0][1]==1
            assert t.update([])==[]
            t.tracks[0].filter.x[6:]=[-30,-90]  # deliberate shrinkage toy
        assert base.update(observations)==[]
        out=fixed.update(observations)
        assert out[0][1]==1 and fixed.events[-1]['stage']==stage
        assert fixed.events[-1]['matching_size_source']=='last_observation'
    # Without an observation, even the altered-size prediction leaves KF state/P identical.
    a=Tracker(Config(low_recovery_gap=1));b=Tracker(Config(low_recovery_gap=1,hold_lost_size=True))
    for t in [a,b]:
        t.update(high);t.update([]);t.tracks[0].filter.x[6:]=[-30,-90];t.update([])
    assert np.array_equal(a.tracks[0].filter.x,b.tracks[0].filter.x)
    assert np.array_equal(a.tracks[0].filter.P,b.tracks[0].filter.P)
    # Active tracks have exactly the original matching geometry, even with size velocity.
    a=Tracker(Config(low_recovery_gap=1));b=Tracker(Config(low_recovery_gap=1,hold_lost_size=True))
    for t in [a,b]:t.update(high);t.tracks[0].filter.x[6:]=[-30,-90]
    assert a.update(high)==b.update(high)==[] and not b.geometry_audit
    # Expired tracks cannot be revived; low-score boxes never create new tracks.
    t=Tracker(Config(max_missed=1,low_recovery_gap=1,hold_lost_size=True))
    t.update(high);t.update([]);t.update([]);assert t.update(low)==[] and not t.tracks
    # Disabled adapter matches the previous E1 on a varied stream, including KF states.
    rng=np.random.default_rng(20261128)
    old,new=Prior(PriorConfig(low_recovery_gap=1)),Tracker(Config(low_recovery_gap=1))
    for _ in range(150):
        n=int(rng.integers(0,7));xy=rng.uniform(0,150,(n,2))
        det=np.c_[xy,xy+[40,120],rng.uniform(.1,1,n)]
        assert old.update(det)==new.update(det)
        for x,y in zip(old.tracks,new.tracks,strict=True):
            assert x.id==y.id and x.last_seen==y.last_seen and x.state==y.state
            assert np.array_equal(x.filter.x,y.filter.x) and np.array_equal(x.filter.P,y.filter.P)
    checks=dict(center_preserved_last_observed_size_used=True,helper_inputs_unchanged=True,
        lost_high_relink_toy=True,lost_low_relink_toy=True,active_geometry_unchanged=True,
        no_measurement_Kalman_state_and_covariance_identical=True,
        expiry_and_no_low_births_preserved=True,disabled150_frame_outputs_states_exact=True)
    (HERE/'test_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))


if __name__=='__main__':main()

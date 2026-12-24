"""Mechanism tests: missing-frame eligibility and real-observation-only output."""
from run import tracker_class,replace,save,OUT
import numpy as np

def main():
    T=tracker_class();vectors=np.ones((1,64),np.float32);empty=np.empty((0,5));ev=np.empty((0,64),np.float32)
    def probe(gap,missed):
        t=T(30,0);t.config=replace(t.config,low_recovery_gap=gap)
        first=t.update([[0,0,20,40,.9]],vectors);assert first[0][1]==1
        for _ in range(missed):assert t.update(empty,ev)==[]
        out=t.update([[0,0,20,40,.2]],vectors)
        return out,t
    for missed in [1,2,4,8]:
        for allowed in [0,1,2,4,8]:
            out,t=probe(allowed,missed);assert bool(out)==(allowed>=missed),(allowed,missed)
            if out:assert out[0][1]==1 and t.events[-1]['stage']=='recovery'
    for allowed in [0,1,2,4,8]:
        out,t=probe(allowed,0);assert out and t.events[-1]['stage']=='low'
    t=T(30,0);assert t.update([[0,0,20,40,.2]],vectors)==[] and len(t.tracks)==0
    for threshold in [.15,.2,.25,.3,.35]:
        t=T(30,0);t.config=replace(t.config,high_iou=threshold);t.update([[0,0,20,40,.9]],vectors)
        result=t.update([[13,0,33,40,.9]],vectors)
        assert bool(result)==(threshold<=7/33)
        if result:assert result[0][1]==1
    save(OUT/'control_tests.json',dict(missed_frame_boundary_cases=20,consecutive_low_stage_cases=5,high_IoU_boundary_cases=5,no_prediction_only_outputs=True,no_low_score_births=True))
    print('PASS: 20 recovery boundaries; consecutive low matching; no invented boxes/low births.')
if __name__=='__main__':main()

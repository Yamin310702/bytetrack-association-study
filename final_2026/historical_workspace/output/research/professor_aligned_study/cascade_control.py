"""Constructed intervention: one rejected low hit can break later low updates."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("professor_cascade_context",HERE/"run_study.py")
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)


def main():
    box=np.array([100.,100.,140.,200.])
    return_box=box+np.array([6.,0.,6.,0.])
    sequence=[(box,.9),(box,.9),(box+np.array([13.,0.,13.,0.]),.2),
              (return_box,.2),(return_box,.2),(return_box,.9)]
    cases={}
    for name in ("iou010","euclidean010","mahalanobis010"):
        tracker=c.variants.create(name,30)
        rows=[]
        for frame,(b,score) in enumerate(sequence,1):
            eligible=bool(tracker.tracks and tracker.tracks[0].confirmed and tracker.tracks[0].last_seen==frame-1)
            obs=tracker.update([c.m.original.Detection(b.copy(),score)])
            row=dict(frame=frame,score=score,output_ids=[o.track_id for o in obs],stages=[o.stage for o in obs],
                low_stage_was_eligible=eligible,last_seen=tracker.tracks[0].last_seen)
            if frame>=3:
                e,m,s,_=c.variants.squared_distances(tracker.tracks[0],[c.m.original.Detection(b.copy(),score)])
                row.update(hypothetical_euclidean_d2=float(e[0]),hypothetical_mahalanobis_d2=float(m[0]))
            rows.append(row)
        cases[name]=dict(frames=rows,gate_rejected_edges=int(tracker.gate_counters["gate_rejected_edges"]))
    assert all(cases["iou010"]["frames"][f-1]["output_ids"]==[1] for f in (3,4,5,6))
    assert all(cases["mahalanobis010"]["frames"][f-1]["output_ids"]==[1] for f in (3,4,5,6))
    assert all(cases["euclidean010"]["frames"][f-1]["output_ids"]==[] for f in (3,4,5))
    assert cases["euclidean010"]["frames"][5]["output_ids"]==[1]
    assert cases["euclidean010"]["gate_rejected_edges"]==1
    assert cases["euclidean010"]["frames"][3]["hypothetical_euclidean_d2"]<c.variants.GATE
    c.m.study.save_json(c.OUT/"cascade_control.json",dict(all_assertions_passed=True,
        scope="Synthetic mechanism test, not a quantified causal attribution of dataset-wide FN.",
        interpretation="At frame 3 Euclidean rejects an IoU-eligible low box. At frames 4-5 the original low-score stage does not consider the now-lost track, even when the residual would pass the gate. A high box at frame 6 reconnects track 1.",cases=cases))
    print("PASS: one Euclidean gate rejection causes three missing low outputs in this toy sequence; high-score reactivation succeeds.")


if __name__=="__main__":main()

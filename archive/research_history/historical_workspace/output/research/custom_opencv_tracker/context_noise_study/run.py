"""Evaluate confidence-plus-competition measurement noise on seven MOT17 scenes."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
ROOT=PROJECT/"all_scenes_results"
sys.path.insert(0,str(PROJECT))
import all_scenes as study
import tracker as original
from context_tracker import EVENTS,create_tracker

spec=importlib.util.spec_from_file_location("score_noise_evaluation",PROJECT/"recovery_noise_study/run.py")
evaluation=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=evaluation
spec.loader.exec_module(evaluation)
VARIANTS=("adaptive","recover_gap1","score_scaled_R","context_scaled_R")


def replay(infos):
    checks={};events=[]
    for info in infos:
        scene=info["name"]
        with np.load(ROOT/"cache"/f"{scene}.npz") as data:boxes,offsets=data["boxes"],data["offsets"]
        for variant in VARIANTS:
            policy={"recover_gap1":"base","score_scaled_R":"score","context_scaled_R":"context"}.get(variant)
            tracker=(original.Tracker("adaptive",buffer=info["fps"]) if policy is None
                     else create_tracker(policy,info["fps"]))
            EVENTS.clear();rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=tracker.update([original.Detection(d[:4],float(d[4])) for d in boxes[start:end]])
                assert len({o.track_id for o in obs})==len(obs)
                assert len({id(o.detection) for o in obs})==len(obs)
                for o in obs:
                    x,y,right,bottom=o.detection.xyxy
                    rows.append([frame,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
            target=HERE/"trackers"/variant/"data"/f"{scene}.txt"
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("w",newline="") as stream:csv.writer(stream).writerows(rows)
            if variant!="context_scaled_R":
                old=PROJECT/"recovery_noise_study/trackers"/variant/"data"/f"{scene}.txt"
                checks[scene+"/"+variant]=np.array_equal(np.asarray(rows),np.loadtxt(old,delimiter=","))
                assert checks[scene+"/"+variant]
            events.extend(dict(scene=scene,variant=variant,**event) for event in EVENTS)
        print(scene,"four variants replayed and controls matched",flush=True)
    study.write_rows(HERE/"context_events.csv",events)
    return checks


def main():
    infos=[study.scene_info(Path("/Users/yaminmyataung/Downloads/MOT17/train"),n,None) for n in study.SCENE_NUMBERS]
    plan=dict(rule="Recovery correction: use base R if any other recent confirmed track has IoU >=0.30 with this detection; otherwise use R*(0.60/score).",
              context_snapshot="Predicted boxes and confirmation/last_seen states frozen before any current-frame assignment.",
              recent_track="Confirmed before this frame and last observed within two frames.",
              competition_iou=.30,threshold_basis="Same numerical cutoff as the existing first-stage IoU gate; one selected setting.",
              variants=VARIANTS,frames=sum(i["frames"] for i in infos),scenes=[i["name"] for i in infos],
              parameter_sweep=False,frame_specific_rules=False,
              scope="Development rule following inspection of failure cases; all seven scenes were observed previously.",
              source_sha256=hashlib.sha256((PROJECT/"tracker.py").read_bytes()).hexdigest(),
              context_code_sha256=hashlib.sha256((HERE/"context_tracker.py").read_bytes()).hexdigest())
    (HERE/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    checks=replay(infos)
    evaluation.HERE=HERE
    evaluation.ROOT=ROOT
    evaluation.VARIANTS=VARIANTS
    evaluation.evaluate(infos)
    with (HERE/"metrics.csv").open() as stream:current=list(csv.DictReader(stream))
    with (PROJECT/"recovery_noise_study/metrics.csv").open() as stream:
        refs={(r["sequence"],r["variant"]):r for r in csv.DictReader(stream)}
    for row in current:
        if row["variant"]=="context_scaled_R":continue
        prior=refs[row["sequence"],row["variant"]]
        assert row==prior,(row,prior)
    (HERE/"checks.json").write_text(json.dumps(dict(reference_prediction_arrays_identical=checks,
        reference_metric_rows_identical=24,unique_track_and_detection_assignment=True),indent=2)+"\n")


if __name__=="__main__":
    main()

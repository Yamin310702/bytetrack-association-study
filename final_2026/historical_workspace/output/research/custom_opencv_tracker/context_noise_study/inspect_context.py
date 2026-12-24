"""Measure assignment competition on the original and score-scaled recovery histories."""
import csv,json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
ROOT=PROJECT/"all_scenes_results"
sys.path.insert(0,str(PROJECT))
import all_scenes as study
from tracker import Detection
from context_tracker import EVENTS,create_tracker

out=[];checks={}
for number in study.SCENE_NUMBERS:
 scene=f"MOT17-{number}-FRCNN"
 info=study.scene_info(Path("/Users/yaminmyataung/Downloads/MOT17/train"),number,None)
 with np.load(ROOT/"cache"/f"{scene}.npz") as data:boxes,offsets=data["boxes"],data["offsets"]
 for policy,reference in (("base","recover_gap1"),("score","score_scaled_R")):
  tracker=create_tracker(policy,info["fps"]);EVENTS.clear();rows=[]
  for f,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   obs=tracker.update([Detection(d[:4],float(d[4])) for d in boxes[start:end]])
   for o in obs:
    x,y,right,bottom=o.detection.xyxy
    rows.append([f,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
  prior=PROJECT/"recovery_noise_study/trackers"/reference/"data"/f"{scene}.txt"
  assert np.array_equal(np.asarray(rows),np.loadtxt(prior,delimiter=","))
  checks[scene+"/"+policy]=True
  out.extend(dict(scene=scene,policy=policy,**r) for r in EVENTS)
 print(scene,"context logging preserves both reference outputs",flush=True)
study.write_rows(HERE/"reference_context_events.csv",out)
(HERE/"inspection_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
for r in out:
 if r["policy"]=="score" and (r["scene"],r["frame"]) in (
    ("MOT17-10-FRCNN",231),("MOT17-02-FRCNN",420),("MOT17-04-FRCNN",18)):
  print(r)

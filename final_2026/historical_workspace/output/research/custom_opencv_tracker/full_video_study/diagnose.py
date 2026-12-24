"""Quantify candidate availability, track lifecycles and stage-level errors."""
from collections import Counter
import csv,json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"analysis"
sys.path.insert(0,str(HERE.parent))
from tracker import Tracker,Detection
sys.path.insert(0,str(HERE.parents[1]/"stage2_score_experiment"))
from run import write_rows
gt=np.loadtxt(HERE/"gt/MOT17-02-FRCNN/gt/gt.txt",delimiter=",")
gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
with np.load(HERE/"detections.npz") as cache:
 boxes,offsets=cache["boxes"],cache["offsets"]
with (OUT/"tracking_output_labels.csv").open() as stream:
 outcomes={(r["mode"],int(r["frame"]),int(r["track_id"])):r for r in csv.DictReader(stream)}
hits={mode:{(r["frame"],r["gt_id"]) for r in []} for mode in ()}
mode_hits={}
for mode in ("fixed-010","fixed-015","adaptive"):
 mode_hits[mode]={(int(row["frame"]),int(row["gt_id"])) for (m,_,_),row in outcomes.items() if m==mode and row["outcome"]=="TP"}
counts={}
height_summary=Counter()
candidate_rows=[]
for r in gt:
 f,person=int(r[0]),int(r[1])
 d=boxes[offsets[f-1]:offsets[f]]
 xy=d[:,:4]*2
 b=np.r_[r[2:4],r[2:4]+r[4:6]]
 inter=np.maximum(np.minimum(b[2:],xy[:,2:])-np.maximum(b[:2],xy[:,:2]),0).prod(axis=1)
 union=np.prod(b[2:]-b[:2])+(xy[:,2:]-xy[:,:2]).prod(axis=1)-inter
 iou=inter/union
 valid=iou>=.5
 max_score=float(d[valid,4].max()) if valid.any() else None
 size="height <60px" if r[5]<60 else "height 60-119px" if r[5]<120 else "height >=120px"
 candidate_rows.append(dict(frame=f,gt_id=person,gt_visibility=r[8],gt_height=r[5],
                            height_at_model_input=r[5]/3,any_candidate=bool(valid.any()),
                            high_candidate=bool(valid.any() and max_score>=.6),
                            max_candidate_score=max_score,
                            fixed010_matched=(f,person) in mode_hits["fixed-010"]))
 for key in (size,"all"):
  height_summary[key,"gt"]+=1
  height_summary[key,"raw_candidate"]+=int(valid.any())
  height_summary[key,"track_matched"]+=int((f,person) in mode_hits["fixed-010"])
 if (f,person) not in mode_hits["fixed-010"]:
  counts["high_candidate_available" if max_score is not None and max_score>=.6 else
         "only_low_candidates_available" if max_score is not None else "no_candidate"]=counts.get(
      "high_candidate_available" if max_score is not None and max_score>=.6 else
      "only_low_candidates_available" if max_score is not None else "no_candidate",0)+1
write_rows(OUT/"gt_candidate_availability.csv",candidate_rows)
sizes=[]
for group in ("height <60px","height 60-119px","height >=120px","all"):
 n=height_summary[group,"gt"]
 sizes.append(dict(group=group,gt=n,raw_candidate=height_summary[group,"raw_candidate"],
                   fixed010_matches=height_summary[group,"track_matched"],
                   recall_pct=100*height_summary[group,"track_matched"]/n))
write_rows(OUT/"coverage_by_size.csv",sizes)

stages=Counter();lifecycle={}
for mode in ("fixed-010","fixed-015","adaptive"):
 tracker=Tracker(mode,buffer=30)
 confirmed=set();births=set();scores_near=[];active_floors=Counter()
 for f,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
  if mode=="adaptive":
   for t in tracker.tracks:
    if t.confirmed and t.last_seen==f-1:
     active_floors["0.15" if f-t.last_high>=3 else "0.10"]+=1
  observations=tracker.update([Detection(d[:4],float(d[4])) for d in boxes[start:end]])
  births.update(t.id for t in tracker.tracks)
  confirmed.update(t.id for t in tracker.tracks if t.confirmed)
  for o in observations:
   label=outcomes[mode,f,o.track_id]["outcome"]
   stages[mode,o.stage,label]+=1
 lifecycle[mode]=dict(born=len(births),confirmed=len(confirmed),never_confirmed=len(births-confirmed),
                      active_track_frame_floors=dict(active_floors))
stage_rows=[dict(mode=m,stage=s,outcome=l,boxes=n) for (m,s,l),n in sorted(stages.items())]
write_rows(OUT/"stage_errors.csv",stage_rows)
# Differences between adaptive and fixed-015 after exporting the same keyed records.
def mapped(mode):
 data=np.loadtxt(HERE/"trackers"/mode/"data/MOT17-02-FRCNN.txt",delimiter=",")
 return {(int(r[0]),int(r[1])):r for r in data}
a,b=mapped("fixed-015"),mapped("adaptive")
extras=[]
for key in sorted(b.keys()-a.keys()):
 r=b[key]
 extras.append(dict(frame=key[0],track_id=key[1],score=float(r[6]),
                    outcome=outcomes["adaptive",*key]["outcome"]))
diff=dict(adaptive_extra=extras,fixed015_extra=[list(k) for k in sorted(a.keys()-b.keys())],
          common_rows_changed=sum(not np.array_equal(a[k],b[k]) for k in a.keys()&b.keys()))
result=dict(fixed010_miss_categories=counts,coverage_by_size=sizes,lifecycle=lifecycle,
            stage_counts=stage_rows,adaptive_versus_fixed015=diff)
(OUT/"diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

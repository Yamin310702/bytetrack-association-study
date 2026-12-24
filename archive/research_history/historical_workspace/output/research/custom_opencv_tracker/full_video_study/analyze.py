"""Audit detector coverage, tracking policies and aligned MOT17 ground truth."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tracker import Detection,Tracker
sys.path.insert(0,str(HERE.parents[1]/"stage2_score_experiment"))
from run import evaluator_modules,write_rows

SCENE="MOT17-02-FRCNN"
MODES=("fixed-010","fixed-015","adaptive")
GT=HERE/"gt"/SCENE/"gt/gt.txt"
SOURCE=Path("/Users/yaminmyataung/Downloads/MOT17/train/MOT17-02-FRCNN/img1")
VIDEO=Path("/Users/yaminmyataung/Downloads/MOT17-02-DPM-raw.mp4")
OUT=HERE/"analysis"
OUT.mkdir(exist_ok=True)
gt=np.loadtxt(GT,delimiter=",")
ped=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
gt_lookup={(int(r[0]),int(r[1])):r for r in ped}
with np.load(HERE/"detections.npz") as data:
    boxes,offsets=data["boxes"],data["offsets"]
assert boxes.shape[1]==5 and np.isfinite(boxes).all() and len(offsets)==601
assert ((boxes[:,4]>=.1)&(boxes[:,4]<=1)).all()
assert (boxes[:,2:4]>boxes[:,:2]).all()
for floor in (.1,.15,.6):
    rows=[]
    for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        for index,d in enumerate(boxes[start:end],1):
            if d[4]>=floor:
                x,y,right,bottom=d[:4]*2
                rows.append([frame,len(rows)+1,x,y,right-x,bottom-y,d[4],-1,-1,-1])
    target=HERE/"trackers"/f"detector_{floor:.2f}"/"data"/f"{SCENE}.txt"
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(target,rows,delimiter=",",fmt="%.12g")

dataset_class,metrics=evaluator_modules(HERE/"vendor")
variants=list(MODES)+["detector_0.10","detector_0.15","detector_0.60"]
cfg=dataset_class.get_default_dataset_config()
cfg.update(GT_FOLDER=str(HERE/"gt"),TRACKERS_FOLDER=str(HERE/"trackers"),
           TRACKERS_TO_EVAL=variants,BENCHMARK="MOT17",SPLIT_TO_EVAL="train",
           SKIP_SPLIT_FOL=True,DO_PREPROC=True,SEQ_INFO={SCENE:600},PRINT_CONFIG=False)
dataset=dataset_class(cfg)
matched={};outcomes={};summaries=[];details=[];evaluated_counts={}
def visibility_group(value):
    return "<30%" if value<.3 else "30-70%" if value<.7 else ">=70%"
for variant in variants:
    raw=dataset.get_raw_seq_data(variant,SCENE)
    data=dataset.get_preprocessed_seq_data(raw,"pedestrian")
    assigned={}
    def observe(frame,track,person,iou,switch):
        assigned[frame,track]=(person,iou,switch)
    metrics[0].observe_match=observe
    clear=metrics[0].eval_sequence(data)
    matches={(frame,person):(track,iou,switch) for (frame,track),(person,iou,switch) in assigned.items()}
    matched[variant]=matches
    outcomes[variant]={}
    for f in range(600):
        rawids=raw["tracker_ids"][f]
        retained=set(data["original_tracker_ids"][f])
        for track in rawids:
            m=assigned.get((f+1,int(track)))
            label="ignored" if track not in retained else "TP" if m else "FP"
            outcomes[variant][f+1,int(track)]=(label,m)
            if variant in MODES:
                details.append(dict(mode=variant,frame=f+1,track_id=int(track),outcome=label,
                                    gt_id=m[0] if m else "",gt_iou=m[1] if m else "",
                                    id_switch=m[2] if m else ""))
    assert sum(label=="TP" for label,m in outcomes[variant].values())==clear["CLR_TP"]
    assert sum(label=="FP" for label,m in outcomes[variant].values())==clear["CLR_FP"]
    assert len(gt_lookup)-len(matches)==clear["CLR_FN"]
    evaluated_counts[variant]=dict(output_boxes=sum(len(r) for r in raw["tracker_ids"]),
                                   TP=int(clear["CLR_TP"]),FP=int(clear["CLR_FP"]),
                                   FN=int(clear["CLR_FN"]),
                                   ignored=sum(label=="ignored" for label,m in outcomes[variant].values()))
    for group in ("all","<30%","30-70%",">=70%"):
        keys={k for k,r in gt_lookup.items() if group=="all" or visibility_group(r[8])==group}
        hits=keys&matches.keys()
        summaries.append(dict(variant=variant,visibility=group,gt_boxes=len(keys),
                              matched=len(hits),missed=len(keys)-len(hits),
                              recall_pct=100*len(hits)/len(keys)))
write_rows(OUT/"coverage.csv",summaries)
write_rows(OUT/"tracking_output_labels.csv",details)

# Track the history that selected each second-stage score floor.
policy_rows=[];stage_counts={}
for mode in MODES:
    tracker=Tracker(mode,buffer=30)
    replay=[]
    candidates=Counter()
    for f,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        previous={t.id:t.last_high for t in tracker.tracks}
        obs=tracker.update([Detection(d[:4],float(d[4])) for d in boxes[start:end]])
        for o in obs:
            x,y,right,bottom=o.detection.xyxy*2
            replay.append([f,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
            state=outcomes[mode][f,o.track_id]
            if o.stage=="low":
                elapsed=f-previous[o.track_id]
                floor=.15 if mode=="fixed-015" or (mode=="adaptive" and elapsed>=3) else .1
                policy_rows.append(dict(mode=mode,frame=f,track_id=o.track_id,score=o.detection.score,
                                        frames_since_high=elapsed,floor=floor,
                                        outcome=state[0],gt_id=state[1][0] if state[1] else ""))
            candidates[o.stage]+=1
    saved=np.loadtxt(HERE/"trackers"/mode/"data"/f"{SCENE}.txt",delimiter=",")
    assert np.array_equal(np.asarray(replay),saved),mode
    stage_counts[mode]=dict(candidates)
write_rows(OUT/"second_stage_history.csv",policy_rows)

# Partition misses by whether a current raw detector box could cover that GT box.
miss_reasons=[]
for mode in MODES:
    counts=Counter()
    for key,r in gt_lookup.items():
        if key in matched[mode]:
            continue
        f=key[0]
        d=boxes[offsets[f-1]:offsets[f],:4]*2
        b=np.r_[r[2:4],r[2:4]+r[4:6]]
        overlap=np.maximum(np.minimum(b[2:],d[:,2:])-np.maximum(b[:2],d[:,:2]),0).prod(axis=1)
        union=np.prod(b[2:]-b[:2])+(d[:,2:]-d[:,:2]).prod(axis=1)-overlap
        has_candidate=bool(np.any(overlap/union>=.5))
        counts["raw_candidate_available" if has_candidate else "no_raw_candidate_iou_0.5"]+=1
    miss_reasons.append(dict(mode=mode,**counts))
write_rows(OUT/"miss_breakdown.csv",miss_reasons)

# Count output changes with their CLEAR outcomes using each run's original IDs.
fixed=np.loadtxt(HERE/"trackers/fixed-010/data"/f"{SCENE}.txt",delimiter=",")
fixed_map={(int(r[0]),int(r[1])):r for r in fixed}
differences={}
for mode in ("fixed-015","adaptive"):
    rows=np.loadtxt(HERE/"trackers"/mode/"data"/f"{SCENE}.txt",delimiter=",")
    other={(int(r[0]),int(r[1])):r for r in rows}
    removed=Counter(outcomes["fixed-010"][k][0] for k in fixed_map.keys()-other.keys())
    added=Counter(outcomes[mode][k][0] for k in other.keys()-fixed_map.keys())
    common=fixed_map.keys()&other.keys()
    differences[mode]=dict(removed_by_fixed_id=dict(removed),added_by_own_id=dict(added),
                          common_rows_changed=sum(not np.array_equal(fixed_map[k],other[k]) for k in common),
                          note="Output IDs can diverge between runs. These counts compare exported keys; GT outcomes are run-specific.")
# Compare coverage by GT identity and original frame, independent of numeric tracker ID.
paired=[]
for mode in ("fixed-015","adaptive"):
    a,b=matched["fixed-010"],matched[mode]
    for change,keys in (("lost",a.keys()-b.keys()),("gained",b.keys()-a.keys())):
        for key in sorted(keys):
            r=gt_lookup[key]
            paired.append(dict(mode=mode,change=change,frame=key[0],gt_id=key[1],
                               visibility=float(r[8]),box_height=float(r[5]),
                               score="",reference_track_id=a[key][0] if key in a else "",
                               variant_track_id=b[key][0] if key in b else ""))
if paired:write_rows(OUT/"paired_gt_coverage_changes.csv",paired)

# Verify source-video frame correspondence at multiple points.
cap=cv2.VideoCapture(str(VIDEO));align=[]
for f in (1,100,300,386,600):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f-1);ok,im=cap.read();assert ok
    img=cv2.imread(str(SOURCE/f"{f:06}.jpg"));assert img.shape[:2]==(1080,1920)
    expected=cv2.resize(img,(960,540))
    error=float(np.abs(im.astype(float)-expected.astype(float)).mean())
    assert error<10,(f,error)
    align.append(dict(frame=f,mean_absolute_pixel_difference=error))
cap.release()

summary=dict(evaluated_counts=evaluated_counts,stage_counts=stage_counts,
             same_detections_sha256=hashlib.sha256((HERE/"detections.npz").read_bytes()).hexdigest(),
             alignment=align,policy_output_replay_exact=True,miss_breakdown=miss_reasons,
             differences=differences,adaptive_floors=dict(Counter(str(r["floor"]) for r in policy_rows if r["mode"]=="adaptive")),
             adaptive_low_score_band=dict(Counter(r["outcome"] for r in policy_rows if r["mode"]=="adaptive" and r["score"]<.15)))
(OUT/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
print("COVERAGE")
for r in summaries:print(r)
print("PAIRED GT",Counter((r["mode"],r["change"]) for r in paired))

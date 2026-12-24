"""Isolate birth, confirmation and low-score recovery changes using one cache."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
SOURCE=PROJECT/"full_video_study"
SCENE="MOT17-02-FRCNN"
sys.path.insert(0,str(PROJECT))
from tracker import Detection,Tracker
sys.path.insert(0,str(PROJECT.parent/"stage2_score_experiment"))
from run import evaluator_modules,write_rows

CONFIGS={
 "fixed-010":dict(mode="fixed-010"),
 "fixed-015":dict(mode="fixed-015"),
 "adaptive":dict(mode="adaptive"),
 "birth_040":dict(mode="adaptive",birth_threshold=.40),
 "confirm_040":dict(mode="adaptive",confirmation_floor=.40),
 "recover_gap1":dict(mode="adaptive",low_recovery_gap=1),
}


def synthetic_controls():
    box=np.array([10.,10.,40.,110.])
    def sequence(config,scores):
        tracker=Tracker(**config)
        return [tracker.update([] if score is None else [Detection(box.copy(),score)]) for score in scores]
    assert not sequence(CONFIGS["adaptive"],[.40,.90])[-1]
    out=sequence(CONFIGS["birth_040"],[.40,.90])
    assert out[-1][0].track_id==1
    assert not sequence(CONFIGS["adaptive"],[.90,.40])[-1]
    assert sequence(CONFIGS["confirm_040"],[.90,.40])[-1][0].stage=="confirmation"
    assert not sequence(CONFIGS["adaptive"],[.90,.90,None,.40])[-1]
    assert sequence(CONFIGS["recover_gap1"],[.90,.90,None,.40])[-1][0].stage=="recovery"
    assert not sequence(CONFIGS["recover_gap1"],[.90,.90,None,None,.40])[-1]
    assert not sequence(CONFIGS["recover_gap1"],[.40,.40])[-1]
    # One detection may be used by at most one returned track.
    tracker=Tracker(**CONFIGS["recover_gap1"])
    for score in (.9,.9,None,.4):
        out=tracker.update([] if score is None else [Detection(box.copy(),score)])
        assert len(out)<=1
    return True


def replay():
    with np.load(SOURCE/"detections.npz",allow_pickle=False) as data:
        boxes,offsets=data["boxes"],data["offsets"]
    assert len(offsets)==601 and len(boxes)==offsets[-1]
    stages=[];controls={};events=[]
    for name,config in CONFIGS.items():
        tracker=Tracker(**config,buffer=30)
        rows=[];counts=Counter();confirmed=set()
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            detections=[Detection(d[:4],float(d[4])) for d in boxes[start:end]]
            observations=tracker.update(detections)
            assert len({o.track_id for o in observations})==len(observations)
            assert len({id(o.detection) for o in observations})==len(observations)
            confirmed.update(t.id for t in tracker.tracks if t.confirmed)
            for o in observations:
                x,y,right,bottom=o.detection.xyxy*2
                rows.append([frame,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
                counts[o.stage]+=1
                events.append(dict(variant=name,frame=frame,track_id=o.track_id,stage=o.stage,
                                   score=o.detection.score))
        path=HERE/"trackers"/name/"data"/f"{SCENE}.txt"
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",newline="") as stream:csv.writer(stream).writerows(rows)
        if name in ("fixed-010","fixed-015","adaptive"):
            old=SOURCE/"trackers"/name/"data"/f"{SCENE}.txt"
            controls[name]=np.array_equal(np.loadtxt(old,delimiter=","),np.asarray(rows))
            assert controls[name],f"Default behavior changed: {name}"
        stages.append(dict(variant=name,created=tracker.next_id-1,confirmed=len(confirmed),
                           **{k:counts[k] for k in ("high","low","confirmation","recovery")}))
        print(name,"output boxes",len(rows),flush=True)
    write_rows(HERE/"stages.csv",stages)
    return controls,events


def evaluate(events):
    dataset_class,metrics=evaluator_modules(SOURCE/"vendor")
    config=dataset_class.get_default_dataset_config()
    config.update(GT_FOLDER=str(SOURCE/"gt"),TRACKERS_FOLDER=str(HERE/"trackers"),
                  TRACKERS_TO_EVAL=list(CONFIGS),BENCHMARK="MOT17",SPLIT_TO_EVAL="train",
                  SKIP_SPLIT_FOL=True,DO_PREPROC=True,SEQ_INFO={SCENE:600},PRINT_CONFIG=False)
    dataset=dataset_class(config)
    gt=np.loadtxt(SOURCE/"gt"/SCENE/"gt/gt.txt",delimiter=",")
    low={(int(r[0]),int(r[1])) for r in gt if r[6]!=0 and r[7]==1 and r[8]<.3}
    result_rows=[];event_counts=[]
    for name in CONFIGS:
        raw=dataset.get_raw_seq_data(name,SCENE)
        data=dataset.get_preprocessed_seq_data(raw,"pedestrian")
        observed={};hits=set()
        def observe(frame,track,person,iou,switch):
            observed[frame,track]=(person,iou,switch)
            if (frame,person) in low:hits.add((frame,person))
        metrics[0].observe_match=observe
        results={m.get_name():m.eval_sequence(data) for m in metrics}
        c,h,i=(results[n] for n in ("CLEAR","HOTA","Identity"))
        result_rows.append(dict(variant=name,FP=int(c["CLR_FP"]),FN=int(c["CLR_FN"]),
                                IDSW=int(c["IDSW"]),IDF1=100*float(i["IDF1"]),
                                HOTA=100*float(np.mean(h["HOTA"])),Frag=int(c["Frag"]),
                                low_visibility_recall_pct=100*len(hits)/len(low)))
        counts=Counter()
        for event in events:
            if event["variant"]!=name:continue
            frame,track=event["frame"],event["track_id"]
            match=observed.get((frame,track))
            kept=track in data["original_tracker_ids"][frame-1]
            event["outcome"]="ignored" if not kept else "TP" if match else "FP"
            event["gt_id"]=match[0] if match else ""
            event["id_switch"]=match[2] if match else ""
            counts[event["stage"],event["outcome"]]+=1
        for (stage,outcome),count in counts.items():
            event_counts.append(dict(variant=name,stage=stage,outcome=outcome,observations=count))
    write_rows(HERE/"metrics.csv",result_rows)
    write_rows(HERE/"stage_outcomes.csv",event_counts)
    write_rows(HERE/"events.csv",events)
    with (SOURCE/"metrics.csv").open() as stream:
        references={r["mode"]:r for r in csv.DictReader(stream)}
    for row in result_rows[:3]:
        ref=references[row["variant"]]
        assert all(abs(row[k]-float(ref[k]))<1e-8 for k in ("FP","FN","IDSW","IDF1","HOTA","low_visibility_recall_pct"))
    for row in result_rows:print(row)
    return result_rows


def main():
    plan=dict(sequence=SCENE,frames=600,configs=CONFIGS,reference="adaptive",
              fixed_detector="OpenCV Zoo YOLOX-S 640x640",buffer=30,
              hypotheses=dict(birth_040="Lower only the new-track score requirement; keep high-score confirmation.",
                              confirm_040="Keep high-score birth; allow the next observation to confirm at >=0.40.",
                              recover_gap1="Allow confirmed lost tracks to match leftover low-score boxes after one missed frame."),
              scope="Development ablations after diagnosing this scene; one prechosen setting per intervention.",
              baseline_tracker_sha256=hashlib.sha256((PROJECT/"tracker.py").read_bytes()).hexdigest(),
              detection_cache_sha256=hashlib.sha256((SOURCE/"detections.npz").read_bytes()).hexdigest())
    (HERE/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    synthetic=synthetic_controls()
    controls,events=replay()
    evaluate(events)
    (HERE/"checks.json").write_text(json.dumps(dict(synthetic_controls_passed=synthetic,
              baseline_prediction_arrays_identical=controls,baseline_metric_rows_identical=3,
              frames_per_variant=600,unique_track_and_detection_assignment=True),indent=2)+"\n")


if __name__=="__main__":
    main()

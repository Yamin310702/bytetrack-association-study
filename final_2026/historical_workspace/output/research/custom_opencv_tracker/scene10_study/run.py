"""Diagnose the G18 identity split through bounded Scene-10 replay interventions."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
ROOT=PROJECT/"all_scenes_results"
SCENE="MOT17-10-FRCNN"
sys.path.insert(0,str(PROJECT))
from tracker import Tracker,Detection
import all_scenes as study
from recovery_identity_analysis import identity_trace
from run import load_module

CONFIGS={
    "adaptive":None,
    "recover_gap1":set(),
    "skip_recovery_66":{66},
    "skip_recovery_231":{231},
    "skip_recovery_66_231":{66,231},
}


def replay():
    with np.load(ROOT/"cache"/f"{SCENE}.npz") as data:
        boxes,offsets=data["boxes"],data["offsets"]
    assert len(offsets)==655
    stages=[];checks={}
    for name,skip in CONFIGS.items():
        tracker=Tracker("adaptive",buffer=30,low_recovery_gap=0 if skip is None else 1)
        rows=[]
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            tracker.low_recovery_gap=0 if skip is None or frame in skip else 1
            observations=tracker.update([Detection(d[:4],float(d[4])) for d in boxes[start:end]])
            assert len({o.track_id for o in observations})==len(observations)
            assert len({id(o.detection) for o in observations})==len(observations)
            for o in observations:
                x,y,right,bottom=o.detection.xyxy
                rows.append([frame,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
                stages.append(dict(variant=name,frame=frame,track_id=o.track_id,stage=o.stage,score=o.detection.score))
        target=HERE/"trackers"/name/"data"/f"{SCENE}.txt"
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("w",newline="") as f:csv.writer(f).writerows(rows)
        if name in ("adaptive","recover_gap1"):
            old=np.loadtxt(ROOT/"trackers"/name/"data"/f"{SCENE}.txt",delimiter=",")
            checks[name]=np.array_equal(np.asarray(rows),old)
            assert checks[name],name
        if skip:
            cutoff=min(skip)
            reference=np.loadtxt(ROOT/"trackers/recover_gap1/data"/f"{SCENE}.txt",delimiter=",")
            prior=np.asarray(rows);prior=prior[prior[:,0]<cutoff]
            assert np.array_equal(prior,reference[reference[:,0]<cutoff])
        print(name,"replayed",flush=True)
    study.write_rows(HERE/"observations.csv",stages)
    return checks


def evaluate():
    dataset_class,metrics=study.evaluator_modules(study.EVALUATOR)
    metrics=list(metrics)
    identity_module=load_module("trackeval.metrics.scene10_identity",study.EVALUATOR/"trackeval/metrics/identity.py",identity_trace)
    metrics[2]=identity_module.Identity()
    cfg=dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(ROOT/"gt"),TRACKERS_FOLDER=str(HERE/"trackers"),TRACKERS_TO_EVAL=list(CONFIGS),
               BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,DO_PREPROC=True,
               SEQ_INFO={SCENE:654},PRINT_CONFIG=False)
    dataset=dataset_class(cfg)
    rows=[];timeline=[];g18=[]
    for name in CONFIGS:
        data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,SCENE),"pedestrian")
        original_gt={int(a):int(b) for new,old in zip(data["gt_ids"],data["original_gt_ids"],strict=True)
                     for a,b in zip(new,old,strict=True)}
        original_track={int(a):int(b) for new,old in zip(data["tracker_ids"],data["original_tracker_ids"],strict=True)
                        for a,b in zip(new,old,strict=True)}
        matches={}
        metrics[0].observe_match=lambda f,t,g,i,s:matches.update({(f,g):(t,i,s)})
        def observe_identity(rr,cc,potential,gcounts,tcounts,ng,nt):
            for i,j in zip(rr,cc,strict=True):
                if i>=ng or original_gt[int(i)]!=18:continue
                ranked=np.argsort(-potential[i])[:5]
                g18.append(dict(variant=name,globally_assigned_track=original_track[int(j)] if j<nt else None,
                                global_IDTP=int(potential[i,j]) if j<nt else 0,
                                candidates=[dict(track_id=original_track[int(k)],overlap_frames=int(potential[i,k]))
                                            for k in ranked if potential[i,k]>0]))
        metrics[2].observe_identity=observe_identity
        result={m.get_name():m.eval_sequence(data) for m in metrics}
        c,h,i=(result[k] for k in ("CLEAR","HOTA","Identity"))
        rows.append(dict(variant=name,FP=int(c["CLR_FP"]),FN=int(c["CLR_FN"]),IDSW=int(c["IDSW"]),
                         IDF1=100*float(i["IDF1"]),HOTA=100*float(np.mean(h["HOTA"])),Frag=int(c["Frag"]),
                         IDTP=int(i["IDTP"]),IDFP=int(i["IDFP"]),IDFN=int(i["IDFN"])))
        for f in range(1,655):
            match=matches.get((f,18))
            timeline.append(dict(variant=name,frame=f,gt_id=18,track_id=match[0] if match else "",
                                 gt_iou=match[1] if match else "",id_switch=match[2] if match else ""))
    study.write_rows(HERE/"metrics.csv",rows)
    study.write_rows(HERE/"G18_timeline.csv",timeline)
    (HERE/"G18_identity.json").write_text(json.dumps(g18,indent=2)+"\n")
    with (ROOT/"metrics.csv").open() as stream:
        refs={r["variant"]:r for r in csv.DictReader(stream) if r["sequence"]==SCENE}
    for row in rows[:2]:
        assert all(abs(row[k]-float(refs[row["variant"]][k]))<1e-8 for k in ("FP","FN","IDSW","IDF1","HOTA","Frag"))
    for row in rows:print(row)
    print(json.dumps(g18,indent=2))


def main():
    plan=dict(scene=SCENE,frames=654,reference="recover_gap1",
              disable_recovery_at={k:sorted(v) if v is not None else None for k,v in CONFIGS.items()},
              reason="G18 has direct recovery events at frames 66 and 231. Test their individual and joint consequences.",
              scope="Post-hoc causal probes on development data; frame numbers are diagnostic interventions.",
              tracker_sha256=hashlib.sha256((PROJECT/"tracker.py").read_bytes()).hexdigest(),
              cache_sha256=hashlib.sha256((ROOT/"cache"/f"{SCENE}.npz").read_bytes()).hexdigest())
    (HERE/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    checks=replay()
    evaluate()
    (HERE/"checks.json").write_text(json.dumps(dict(baseline_replays_exact=checks,
                    baseline_metric_rows_matched=2,unchanged_prefixes_before_intervention=True),indent=2)+"\n")


if __name__=="__main__":
    main()

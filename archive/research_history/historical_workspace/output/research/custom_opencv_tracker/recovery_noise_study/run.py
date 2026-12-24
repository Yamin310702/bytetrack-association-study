"""Test one score-dependent Kalman measurement-noise rule on cached detections."""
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
import tracker as original
import all_scenes as study
from recovery_identity_analysis import identity_trace
from run import load_module

VARIANTS=("adaptive","recover_gap1","unit_noise_control","score_scaled_R")
NOISE_LOG=[]


class RecoveryNoiseTrack(original.Track):
    score_scaling=False

    def update(self,detection,frame,*,high):
        recovery=not high and self.confirmed and frame-self.last_seen==2
        covariance=self.filter.measurementNoiseCov.copy()
        scale=0.60/detection.score if recovery and self.score_scaling else 1.0
        if recovery:
            NOISE_LOG.append(dict(frame=frame,track_id=self.id,score=detection.score,
                                  covariance_multiplier=scale))
        self.filter.measurementNoiseCov=covariance*scale
        try:
            return super().update(detection,frame,high=high)
        finally:
            self.filter.measurementNoiseCov=covariance


def noise_tracker(scaling,buffer):
    # Load the identical tracker implementation into its own module, then use
    # the subclass for track creation. The user's source file is read-only.
    name="score_noise_tracker_"+str(scaling)
    spec=importlib.util.spec_from_file_location(name,PROJECT/"tracker.py")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    class ConfiguredTrack(RecoveryNoiseTrack):
        score_scaling=scaling
    module.Track=ConfiguredTrack
    return module.Tracker("adaptive",buffer=buffer,low_recovery_gap=1)


def software_controls():
    box=np.array([10.,10.,40.,110.])
    # A lower-confidence measurement should pull the state less for a fixed prior.
    weak=noise_tracker(True,30)
    plain=noise_tracker(False,30)
    for tracker in (weak,plain):
        tracker.update([original.Detection(box.copy(),.9)])
        tracker.update([original.Detection(box.copy(),.9)])
        tracker.update([])
    shifted=box+np.array([4.,0.,4.,0.])
    for tracker in (weak,plain):
        tracker.update([original.Detection(shifted,.2)])
    a,b=(t.tracks[0].filter.statePost[0,0] for t in (weak,plain))
    assert a<b,(a,b)
    assert np.array_equal(weak.tracks[0].filter.measurementNoiseCov,
                          plain.tracks[0].filter.measurementNoiseCov)
    NOISE_LOG.clear()
    return True


def replay(infos):
    checks={};geometry=[];noise_events=[]
    for info in infos:
        scene=info["name"]
        with np.load(ROOT/"cache"/f"{scene}.npz") as cache:
            boxes,offsets=cache["boxes"],cache["offsets"]
        for variant in VARIANTS:
            if variant in ("adaptive","recover_gap1"):
                tracker=original.Tracker("adaptive",buffer=info["fps"],
                                         low_recovery_gap=int(variant=="recover_gap1"))
            else:
                tracker=noise_tracker(variant=="score_scaled_R",info["fps"])
            NOISE_LOG.clear()
            rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=tracker.update([original.Detection(d[:4],float(d[4])) for d in boxes[start:end]])
                assert len({o.track_id for o in obs})==len(obs)
                assert len({id(o.detection) for o in obs})==len(obs)
                for o in obs:
                    x,y,right,bottom=o.detection.xyxy
                    rows.append([frame,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
                if scene=="MOT17-10-FRCNN" and frame in (231,253):
                    t=next((t for t in tracker.tracks if t.id==55),None)
                    if t is not None:
                        geometry.append(dict(variant=variant,frame=frame,track_id=55,
                                             prior=t.filter.statePre[:,0].tolist(),
                                             posterior=t.filter.statePost[:,0].tolist(),
                                             last_seen=t.last_seen))
            noise_events.extend(dict(scene=scene,variant=variant,**e) for e in NOISE_LOG)
            target=HERE/"trackers"/variant/"data"/f"{scene}.txt"
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("w",newline="") as stream:
                csv.writer(stream).writerows(rows)
            reference="recover_gap1" if variant=="unit_noise_control" else variant
            if reference in ("adaptive","recover_gap1"):
                previous=np.loadtxt(ROOT/"trackers"/reference/"data"/f"{scene}.txt",delimiter=",")
                checks[scene+"/"+variant]=np.array_equal(np.asarray(rows),previous)
                assert checks[scene+"/"+variant],f"Comparator changed: {scene}/{variant}"
        print(scene,"tracking and controls completed",flush=True)
    study.write_rows(HERE/"noise_events.csv",noise_events)
    (HERE/"scene10_states.json").write_text(json.dumps(geometry,indent=2)+"\n")
    return checks


def evaluate(infos):
    dataset_class,metrics=study.evaluator_modules(study.EVALUATOR)
    metrics=list(metrics)
    identity_module=load_module("trackeval.metrics.noise_identity",study.EVALUATOR/"trackeval/metrics/identity.py",identity_trace)
    metrics[2]=identity_module.Identity()
    cfg=dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(ROOT/"gt"),TRACKERS_FOLDER=str(HERE/"trackers"),TRACKERS_TO_EVAL=list(VARIANTS),
               BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,DO_PREPROC=True,
               SEQ_INFO={i["name"]:i["frames"] for i in infos},PRINT_CONFIG=False)
    dataset=dataset_class(cfg)
    rows=[];g18=[]
    with (ROOT/"metrics.csv").open() as stream:
        references={(r["sequence"],r["variant"]):r for r in csv.DictReader(stream)}
    for variant in VARIANTS:
        results={m.get_name():{} for m in metrics}
        coverage={}
        for info in infos:
            scene=info["name"]
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant,scene),"pedestrian")
            gt=np.loadtxt(ROOT/"gt"/scene/"gt/gt.txt",delimiter=",")
            low={(int(r[0]),int(r[1])) for r in gt if r[6]!=0 and r[7]==1 and r[8]<.30}
            hits=set()
            metrics[0].observe_match=lambda f,t,g,i,s:hits.add((f,g)) if (f,g) in low else None
            gt_map={int(n):int(o) for new,old in zip(data["gt_ids"],data["original_gt_ids"],strict=True)
                    for n,o in zip(new,old,strict=True)}
            track_map={int(n):int(o) for new,old in zip(data["tracker_ids"],data["original_tracker_ids"],strict=True)
                       for n,o in zip(new,old,strict=True)}
            def observe_identity(rr,cc,potential,gcounts,tcounts,ng,nt):
                if scene!="MOT17-10-FRCNN":return
                for i,j in zip(rr,cc,strict=True):
                    if i<ng and gt_map[int(i)]==18:
                        g18.append(dict(variant=variant,assigned_track=track_map[int(j)] if j<nt else None,
                                        global_IDTP=int(potential[i,j]) if j<nt else 0))
            metrics[2].observe_identity=observe_identity
            for metric in metrics:
                results[metric.get_name()][scene]=metric.eval_sequence(data)
            coverage[scene]=(len(low),len(hits))
        for metric in metrics:
            per_scene=results[metric.get_name()]
            per_scene["COMBINED_SEQ"]=metric.combine_sequences(per_scene)
        coverage["COMBINED_SEQ"]=tuple(map(sum,zip(*coverage.values())))
        for scene,(total,hits) in coverage.items():
            c,h,i=(results[n][scene] for n in ("CLEAR","HOTA","Identity"))
            row=dict(sequence=scene,variant=variant,FP=int(c["CLR_FP"]),FN=int(c["CLR_FN"]),
                     IDSW=int(c["IDSW"]),Frag=int(c["Frag"]),IDF1=100*float(i["IDF1"]),
                     HOTA=100*float(np.mean(h["HOTA"])),low_visibility_gt=total,
                     low_visibility_matched=hits,low_visibility_recall_pct=100*hits/total if total else None)
            reference="recover_gap1" if variant=="unit_noise_control" else variant
            if reference in ("adaptive","recover_gap1"):
                old=references[scene,reference]
                assert all(abs(float(old[k])-row[k])<1e-8 for k in ("FP","FN","IDSW","Frag","IDF1","HOTA","low_visibility_recall_pct"))
            rows.append(row)
    study.write_rows(HERE/"metrics.csv",rows)
    combined=[r for r in rows if r["sequence"]=="COMBINED_SEQ"]
    study.write_rows(HERE/"combined_metrics.csv",combined)
    (HERE/"scene10_G18.json").write_text(json.dumps(g18,indent=2)+"\n")
    for row in rows:
        if row["sequence"] in ("COMBINED_SEQ","MOT17-10-FRCNN"):
            print(row)
    print("G18:",g18)


def main():
    infos=[study.scene_info(Path("/Users/yaminmyataung/Downloads/MOT17/train"),n,None) for n in study.SCENE_NUMBERS]
    plan=dict(rule="For confirmed-track low-score recovery only, R_effective = R_base * (0.60 / detection_score).",
              selected_before_run=True,parameter_sweep=False,thresholds_changed=False,
              frame_specific_rules=False,scenes=[i["name"] for i in infos],frames=sum(i["frames"] for i in infos),
              scope="Development experiment motivated by Scene-10 frame 231; all seven scenes have been inspected before.",
              tracker_sha256=hashlib.sha256((PROJECT/"tracker.py").read_bytes()).hexdigest(),
              covariance_scope="Scale all four measurement covariance dimensions for the recovery correction, then restore base R.",
              interpretation="Confidence score supplies a heuristic covariance multiplier, not a calibrated variance.")
    (HERE/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    controls=software_controls()
    checks=replay(infos)
    evaluate(infos)
    (HERE/"checks.json").write_text(json.dumps(dict(software_controls_passed=controls,
        baseline_prediction_replays=checks,comparator_metric_rows_matched=24,
        original_tracker_source_sha256=plan["tracker_sha256"]),indent=2)+"\n")


if __name__=="__main__":
    main()

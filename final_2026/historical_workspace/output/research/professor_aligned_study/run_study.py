"""Professor-aligned core algorithm, low-score gating and threshold experiments."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"persistent_birth_study"
sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location("professor_safe_evaluation",BASE/"run_corrected.py")
evaluation=importlib.util.module_from_spec(spec);sys.modules[spec.name]=evaluation;spec.loader.exec_module(evaluation)
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location("professor_gating_variants",HERE/"tracker_variant.py")
variants=importlib.util.module_from_spec(spec);sys.modules[spec.name]=variants;spec.loader.exec_module(variants)
m=evaluation.m
OUT=HERE/"results"


def write(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",choices=("check","run"),default="run")
    args=p.parse_args()
    assert variants.controls();m.verify_frozen_sources()
    inputs=m.datasets();OUT.mkdir(exist_ok=True)
    plan=dict(client_date="2026-11-23",professor_scope=["Independent OpenCV/YOLO/Kalman/IoU tracker","Low-confidence recovery versus FP","Why extra motion distance can hurt","Kalman uncertainty via Mahalanobis versus Euclidean","State-dependent confidence threshold"],
        configs=variants.CONFIGS,scope="MOT17 primary development study; MOT20 supplemental development study. Both were inspected previously.",
        intervention_stage="Second-stage active-confirmed low-confidence association only; high association and lifecycle unchanged.",
        euclidean="Squared center distance divided by mean diagonal of measurement R. This is scale-normalized Euclidean; prediction P is deliberately ignored.",
        mahalanobis="Residual center displacement with S=(H P_pre H^T + R)[:2,:2]; squared Mahalanobis gate.",
        threshold=variants.GATE,threshold_basis="chi-square .95 quantile, 2 center coordinates. Nominal model threshold, not a claim of calibrated 95% coverage.",
        confidence="Fixed .10, fixed .15, or existing state policy: .10 for <=2 frames since last high match; .15 thereafter.",
        controls="Same cached detections, original Kalman Q/R, high .60/IoU .30, low IoU .50, birth .60, high confirmation .60, no low-score births, no extra low-gap recovery, no appearance.",
        no_parameter_sweep=True,frames={b:sum(i["frames"] for i in infos) for b,_,infos in inputs},
        source_sha256={str(f):m.study.sha256(f) for f in (Path(__file__),HERE/"tracker_variant.py",BASE/"run_corrected.py",BASE/"identity_safe.py")},
        references=["https://raw.githubusercontent.com/nwojke/deep_sort/master/deep_sort/kalman_filter.py","https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html"])
    path=OUT/"plan.json"
    # JSON canonicalization normalizes configuration tuples to lists.
    plan=json.loads(json.dumps(plan))
    if path.exists():assert json.loads(path.read_text())==plan,"Protocol changed; use a separate study."
    else:m.study.save_json(path,plan)
    if args.step=="check":print("PASS: uncertainty, analytical distance, adaptive threshold, high/low association controls. Professor-aligned protocol saved.");return
    allrows,selected,rejected,counters=[],[],[],[]
    controls={}
    for benchmark,root,infos in inputs:
        for info in infos:
            scene=info["name"]
            cache=root/"cache"/(scene+".npz")
            metadata=json.loads(cache.with_suffix(".json").read_text());assert m.study.sha256(cache)==metadata["cache_sha256"]
            with np.load(cache) as d:boxes,offsets=d["boxes"],d["offsets"]
            for name in variants.CONFIGS:
                tracker=variants.create(name,info["fps"])
                rows=[];stages=Counter()
                for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    obs=tracker.update([m.original.Detection(d[:4],float(d[4])) for d in boxes[start:end]])
                    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                    for o in obs:
                        x,y,r,b=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,b-y,o.detection.score,-1,-1,-1]);stages[o.stage]+=1
                target=OUT/benchmark/"trackers"/name/"data"/(scene+".txt")
                target.parent.mkdir(exist_ok=True,parents=True)
                with target.open("w",newline="") as f:csv.writer(f).writerows(rows)
                m.study.save_json(target.with_suffix(".json"),dict(prediction_sha256=m.study.sha256(target),cache_sha256=metadata["cache_sha256"]))
                if name.startswith("iou"):
                    # Compare with an independently instantiated original tracker
                    # for all datasets, not only existing exports.
                    plain=m.original.Tracker(variants.CONFIGS[name][0],buffer=info["fps"])
                    reference=[]
                    for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                        for o in plain.update([m.original.Detection(d[:4],float(d[4])) for d in boxes[start:end]]):
                            x,y,r,b=o.detection.xyxy;reference.append([frame,o.track_id,x,y,r-x,b-y,o.detection.score,-1,-1,-1])
                    assert np.array_equal(np.asarray(rows),np.asarray(reference))
                    controls[benchmark+"/"+scene+"/"+name]=True
                    if benchmark=="MOT17":
                        oldname={"iou010":"fixed-010","iou015":"fixed-015","iou_adaptive":"adaptive"}[name]
                        old=np.loadtxt(root/"trackers"/oldname/"data"/(scene+".txt"),delimiter=",",ndmin=2)
                        assert np.array_equal(np.asarray(rows),old)
                    elif name=="iou_adaptive":
                        old=np.loadtxt(root/"trackers/adaptive/data"/(scene+".txt"),delimiter=",",ndmin=2)
                        assert np.array_equal(np.asarray(rows),old)
                selected.extend(dict(benchmark=benchmark,sequence=scene,variant=name,**r) for r in tracker.selected_low)
                rejected.extend(dict(benchmark=benchmark,sequence=scene,variant=name,**r) for r in tracker.rejected_edges)
                counters.append(dict(benchmark=benchmark,sequence=scene,variant=name,**tracker.gate_counters,high_outputs=stages["high"],low_outputs=stages["low"]))
            print(benchmark,scene,"six core variants replayed; original-tracker controls exact",flush=True)
        m.VARIANTS=tuple(variants.CONFIGS)
        allrows.extend(evaluation.evaluate(OUT,benchmark,root,infos))
        write(OUT/"metrics.csv",allrows)
        write(OUT/"combined_metrics.csv",[r for r in allrows if r["sequence"]=="COMBINED_SEQ"])
        write(OUT/"baseline_selected_low.csv",selected)
        write(OUT/"rejected_edges.csv",rejected)
        write(OUT/"gate_counters.csv",counters)
    m.verify_frozen_sources()
    m.study.save_json(OUT/"checks.json",dict(software_controls=True,baseline_original_tracker_replays=controls,
        frozen_original_sources_unchanged=True,audited_identity=True,unique_detection_and_track_outputs=True,
        expected_metric_rows=78,expected_combined_rows=12))
    for r in allrows:
        if r["sequence"]=="COMBINED_SEQ":print(r)


if __name__=="__main__":main()

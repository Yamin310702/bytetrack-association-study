"""Compare full_priority3 against a single prespecified HSV appearance setting."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
PRIORITY=HERE.parent/"confirmed_priority_study"
BASE=HERE.parent/"persistent_birth_study"
sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location("appearance_corrected_evaluator",BASE/"run_corrected.py")
evaluation=importlib.util.module_from_spec(spec);sys.modules[spec.name]=evaluation;spec.loader.exec_module(evaluation)
sys.path.insert(0,str(HERE))
from appearance import create,descriptor,controls,DIM
m=evaluation.m
OUT=HERE/"results"


def features(info,benchmark,root):
    source=root/"cache"/(info["name"]+".npz")
    metadata=json.loads(source.with_suffix(".json").read_text())
    assert m.study.sha256(source)==metadata["cache_sha256"]
    with np.load(source) as d:boxes,offsets=d["boxes"],d["offsets"]
    path=OUT/"features"/(benchmark+"_"+info["name"]+".npz")
    signature=dict(cache_sha256=metadata["cache_sha256"],descriptor_source_sha256=m.study.sha256(HERE/"appearance.py"),
                   inventory_sha256=info["inventory_sha256"],dimensions=DIM)
    record=path.with_suffix(".json")
    if path.exists() and record.exists():
        previous=json.loads(record.read_text())
        assert previous["signature"]==signature and previous["feature_sha256"]==m.study.sha256(path)
        with np.load(path) as d:hist=d["histograms"]
    else:
        hist=np.zeros((len(boxes),DIM),dtype=np.float32)
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            image_path=Path(info["image_dir"])/f'{frame:06}{info["extension"]}'
            image=cv2.imread(str(image_path))
            if image is None or image.shape[:2]!=(info["height"],info["width"]):raise ValueError(image_path)
            for j in range(start,end):hist[j]=descriptor(image,boxes[j,:4])
            if frame%500==0:print(benchmark,info["name"],"HSV features",frame,"/",info["frames"],flush=True)
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("wb") as f:np.savez_compressed(f,histograms=hist)
        m.study.save_json(record,dict(signature=signature,feature_sha256=m.study.sha256(path)))
    assert hist.shape==(len(boxes),DIM) and np.isfinite(hist).all() and np.all(hist>=0)
    sums=hist.sum(axis=1);assert np.all(np.isclose(sums,0)|np.isclose(sums,1,atol=1e-5))
    return boxes,offsets,hist,metadata["cache_sha256"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",choices=("check","run"),default="run")
    args=parser.parse_args()
    assert controls();assert m.software_controls();m.verify_frozen_sources()
    inputs=m.datasets();OUT.mkdir(exist_ok=True)
    plan=dict(client_date="2026-11-23",variants=["full_priority3","appearance0_control","appearance025"],
        descriptor="Central 60% box width, 15%-85% height, clipped. HSV 8x4x4 histogram, L1 normalized. Invalid crops (<4px width or <8px height) fall back to IoU.",
        association="Same eligibility and maximum-cardinality assignment. Within eligible pairs: .75*IoU+.25*Bhattacharyya coefficient. Missing descriptors use IoU.",
        template="Initialize on track birth. EMA .90 old + .10 new only on high-score updates; low-score observations never overwrite template.",
        ranking_only=True,appearance_rejection_threshold=None,parameter_search=False,
        unchanged="Full confirmed-first matching, birth .15, three consecutive observations, original high-born confirmation, IoU/score gates, base R, one-frame low recovery and one-second buffer.",
        descriptor_probe="Offline GT-crop pairs at 10%,50%,90% of each scene and the following frame; compare same identity with nearest other person's crop. No GT in tracker.",
        scope="MOT17/MOT20 are inspected development data. This is a weak color baseline, not deep person ReID or a novelty claim.",
        frames={b:sum(i["frames"] for i in infos) for b,_,infos in inputs},
        source_sha256={str(p):m.study.sha256(p) for p in (Path(__file__),HERE/"appearance.py",PRIORITY/"variant.py",BASE/"run_corrected.py",BASE/"identity_safe.py")})
    path=OUT/"plan.json"
    if path.exists():assert json.loads(path.read_text())==plan,"Protocol changed; use a separate output."
    else:m.study.save_json(path,plan)
    if args.step=="check":print("PASS: appearance ranking, spatial gating, no low-score template drift, three-hit confirmation and frozen-source controls.");return
    previous={(r["benchmark"],r["sequence"]):r for r in csv.DictReader((PRIORITY/"results/metrics.csv").open()) if r["variant"]=="full_priority3"}
    allrows,checks,quality=[],{},[]
    for benchmark,root,infos in inputs:
        for info in infos:
            scene=info["name"]
            boxes,offsets,hist,cache_hash=features(info,benchmark,root)
            quality.append(dict(benchmark=benchmark,sequence=scene,boxes=len(boxes),valid_descriptors=int((hist.sum(axis=1)>0).sum())))
            for variant,weight in (("appearance0_control",0),("appearance025",.25)):
                tracker=create(weight,info["fps"]);rows=[]
                for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    obs=tracker.update([m.original.Detection(d[:4],float(d[4])) for d in boxes[start:end]],hist[start:end])
                    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                    for o in obs:
                        x,y,r,b=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,b-y,o.detection.score,-1,-1,-1])
                target=OUT/benchmark/"trackers"/variant/"data"/(scene+".txt")
                target.parent.mkdir(exist_ok=True,parents=True)
                with target.open("w",newline="") as f:csv.writer(f).writerows(rows)
                m.study.save_json(target.with_suffix(".json"),dict(prediction_sha256=m.study.sha256(target),cache_sha256=cache_hash))
                if weight==0:
                    old=np.loadtxt(PRIORITY/"results"/benchmark/"trackers/full_priority3/data"/(scene+".txt"),delimiter=",",ndmin=2)
                    assert np.array_equal(np.asarray(rows),old),(benchmark,scene)
                    checks[benchmark+"/"+scene]=True
            print(benchmark,scene,"appearance replay complete; zero-weight control exact",flush=True)
        m.VARIANTS=("appearance025",)
        evaluated=evaluation.evaluate(OUT,benchmark,root,infos)
        for (b,scene),r in previous.items():
            if b!=benchmark:continue
            allrows.append(dict(r))
            allrows.append(dict(r,variant="appearance0_control"))
        allrows.extend(evaluated)
        fields=list(evaluated[0]);allrows=[{k:r[k] for k in fields} for r in allrows]
        m.study.write_rows(OUT/"metrics.csv",allrows)
        m.study.write_rows(OUT/"combined_metrics.csv",[r for r in allrows if r["sequence"]=="COMBINED_SEQ"])
        m.study.write_rows(OUT/"feature_coverage.csv",quality)
    m.verify_frozen_sources()
    m.study.save_json(OUT/"checks.json",dict(software_controls=True,zero_weight_reference_predictions_identical=checks,
        audited_identity=True,frozen_sources_unchanged=True,unique_track_and_detection_outputs=True,
        reused_reference_and_control_metric_rows=26,new_metric_rows=13))
    for r in allrows:
        if r["sequence"]=="COMBINED_SEQ":print(r)


if __name__=="__main__":main()

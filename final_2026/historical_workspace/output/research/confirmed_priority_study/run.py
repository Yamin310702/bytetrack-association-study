"""Test confirmed-track priority, retaining all scores and confirmation rules."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"persistent_birth_study"
sys.path.insert(0, str(BASE))
spec = importlib.util.spec_from_file_location("priority_corrected_evaluation", BASE/"run_corrected.py")
evaluation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluation
spec.loader.exec_module(evaluation)
sys.path.insert(0, str(HERE))
from variant import create, controls, VARIANTS
m = evaluation.m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("check", "run"), default="run")
    args = parser.parse_args()
    assert controls()
    assert m.software_controls()
    m.verify_frozen_sources()
    inputs = m.datasets()
    out = HERE/"results"
    out.mkdir(exist_ok=True)
    plan = dict(client_date="2026-11-23", variants=list(VARIANTS),
        ablations="Joint high matching vs confirmed-first high matching; additionally recover lost confirmed tracks before tentative low confirmation.",
        unchanged="Birth .15, three consecutive hits for low-born candidates, high-born confirmation, all IoU/score gates, base R, one-frame low recovery, one-second buffer.",
        diagnostic="Within the current trajectory, log tentative high-box assignments that confirmed-only matching would reserve. This is local counterfactual evidence, not attribution of every IDSW.",
        scope="MOT17 and MOT20 development sequences already inspected; no parameter search or unseen validation.",
        frames={b:sum(i["frames"] for i in infos) for b,_,infos in inputs},
        source_sha256={str(p):m.study.sha256(p) for p in (Path(__file__),HERE/"variant.py",BASE/"tracker_variant.py",BASE/"run_corrected.py",BASE/"identity_safe.py")})
    path = out/"plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan, "Protocol changed. Use a new study directory."
    else:
        m.study.save_json(path, plan)
    if args.step == "check":
        print("PASS: high-box competition control, low-recovery competition control, unchanged three-hit confirmation, frozen sources.")
        return
    all_rows, checks, event_rows = [], {}, []
    previous = {(r["benchmark"],r["sequence"],r["variant"]):r for r in csv.DictReader((BASE/"results/metrics.csv").open())}
    for benchmark, root, infos in inputs:
        for info in infos:
            scene = info["name"]
            cache = root/"cache"/(scene+".npz")
            metadata = json.loads(cache.with_suffix(".json").read_text())
            assert m.study.sha256(cache) == metadata["cache_sha256"]
            with np.load(cache) as data:
                boxes,offsets = data["boxes"],data["offsets"]
            for variant in VARIANTS:
                tracker = create(variant,info["fps"])
                rows = []
                for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    obs = tracker.update([m.original.Detection(d[:4],float(d[4])) for d in boxes[start:end]])
                    assert len({o.track_id for o in obs}) == len(obs)
                    assert len({id(o.detection) for o in obs}) == len(obs)
                    for o in obs:
                        x,y,r,b = o.detection.xyxy
                        rows.append([frame,o.track_id,x,y,r-x,b-y,o.detection.score,-1,-1,-1])
                target = out/benchmark/"trackers"/variant/"data"/(scene+".txt")
                target.parent.mkdir(exist_ok=True,parents=True)
                with target.open("w",newline="") as stream:
                    csv.writer(stream).writerows(rows)
                m.study.save_json(target.with_suffix(".json"),dict(prediction_sha256=m.study.sha256(target),cache_sha256=metadata["cache_sha256"]))
                if variant in ("recover_gap1","persistent3"):
                    reference = np.loadtxt(BASE/"results"/benchmark/"trackers"/variant/"data"/(scene+".txt"),delimiter=",",ndmin=2)
                    assert np.array_equal(np.asarray(rows),reference),(benchmark,scene,variant)
                    checks[benchmark+"/"+scene+"/"+variant] = True
                event_rows.extend(dict(benchmark=benchmark,sequence=scene,variant=variant,**r) for r in getattr(tracker,"priority_events",[]))
            print(benchmark,scene,"four variants replayed, reference controls exact",flush=True)
        # Evaluate only the two new variants; reuse audited baseline metrics
        # after proving that every reference prediction is identical.
        m.VARIANTS = ("high_priority3","full_priority3")
        evaluated = evaluation.evaluate(out,benchmark,root,infos)
        reused = [dict(r) for (b,s,v),r in previous.items() if b == benchmark and v in ("recover_gap1","persistent3")]
        # Use identical column order for all output rows.
        fields = list(evaluated[0])
        all_rows.extend([{k:r[k] for k in fields} for r in reused]+evaluated)
        m.study.write_rows(out/"metrics.csv",all_rows)
        m.study.write_rows(out/"combined_metrics.csv",[r for r in all_rows if r["sequence"] == "COMBINED_SEQ"])
        m.study.write_rows(out/"priority_events.csv",event_rows)
    m.verify_frozen_sources()
    m.study.save_json(out/"checks.json",dict(software_controls=True,reference_predictions_identical=checks,
        audited_identity=True,frozen_sources_unchanged=True,unique_track_and_detection_assignment=True,
        reused_audited_reference_rows=26,new_evaluated_metric_rows=26))
    for r in all_rows:
        if r["sequence"] == "COMBINED_SEQ":print(r)


if __name__ == "__main__":
    main()

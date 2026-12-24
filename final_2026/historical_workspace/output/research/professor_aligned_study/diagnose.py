"""Label baseline low-score outputs offline to explain rejected observations."""
from collections import Counter,defaultdict
import importlib.util
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("professor_diagnostic_context",HERE/"run_study.py")
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)


def main():
    selected=defaultdict(list)
    for r in csv.DictReader((c.OUT/"baseline_selected_low.csv").open()):selected[r["benchmark"],r["sequence"]].append(r)
    summaries=[];labelled=[];cases={}
    for benchmark,root,infos in c.m.datasets():
        cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/"gt"),TRACKERS_FOLDER=str(c.OUT/benchmark/"trackers"),
            TRACKERS_TO_EVAL=["iou010"],BENCHMARK=benchmark,SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,
            DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={i["name"]:i["frames"] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info["name"]
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("iou010",scene),"pedestrian")
            matched={}
            metrics[0].observe_match=lambda f,t,g,i,s:matched.__setitem__((f,t),(g,i,s))
            metrics[0].eval_sequence(data)
            gt=np.loadtxt(root/"gt"/scene/"gt/gt.txt",delimiter=",",ndmin=2)
            gt_lookup={(int(r[0]),int(r[1])):r for r in gt if r[6]!=0 and r[7]==1}
            counts=defaultdict(Counter)
            for row in selected[benchmark,scene]:
                frame,tid=int(row["frame"]),int(row["track_id"])
                match=matched.get((frame,tid));prior=matched.get((frame-1,tid))
                if tid not in data["original_tracker_ids"][frame-1]:label="removed_by_ignore_preprocessing"
                elif match is None:label="clear_false_positive"
                elif prior is None:label="matched_without_previous_frame_gt"
                elif prior[0]==match[0]:label="same_gt_as_previous_frame"
                else:label="different_gt_from_previous_frame"
                euclidean=row["euclidean_would_reject"]=="True"
                mahalanobis=row["mahalanobis_would_reject"]=="True"
                adaptive=int(row["frames_since_high"])>=3 and float(row["score"])<.15
                counts[label].update(outputs=1,euclidean_rejects=int(euclidean),mahalanobis_rejects=int(mahalanobis),
                    adaptive_floor_rejects=int(adaptive),mahalanobis_passes_euclidean_rejects=int(euclidean and not mahalanobis))
                gid=match[0] if match else None
                record=gt_lookup.get((frame,gid))
                row=dict(row,outcome=label,gt_id=gid,prior_gt_id=prior[0] if prior else None,
                         gt_visibility=float(record[8]) if record is not None else None,
                         adaptive_floor_would_reject=adaptive)
                labelled.append(row)
                # Prespecified illustrative categories, earliest per benchmark.
                if label=="same_gt_as_previous_frame" and euclidean and not mahalanobis:
                    cases.setdefault(benchmark+"_euclidean_rejects_useful",row)
                if label=="clear_false_positive" and euclidean:
                    cases.setdefault(benchmark+"_euclidean_rejects_fp",row)
                if label=="clear_false_positive" and mahalanobis:
                    cases.setdefault(benchmark+"_mahalanobis_rejects_fp",row)
                if label=="same_gt_as_previous_frame" and mahalanobis:
                    cases.setdefault(benchmark+"_mahalanobis_rejects_useful",row)
            for label,values in counts.items():summaries.append(dict(benchmark=benchmark,sequence=scene,outcome=label,**values))
            print(benchmark,scene,"baseline low outputs labelled using CLEAR",flush=True)
    c.write(c.OUT/"baseline_low_outcomes.csv",labelled)
    c.write(c.OUT/"baseline_outcome_summary.csv",summaries)
    c.m.study.save_json(c.OUT/"illustrative_cases.json",cases)
    c.m.study.save_json(c.OUT/"diagnostic_notes.json",dict(
        gt_use="Offline outcome labels only; GT never enters tracking.",
        counterfactual="Gate/threshold pass on an unchanged baseline-selected pair. Actual interventions may change later candidates and IDs.",
        selection="IoU/score-selected baseline outputs, not an unbiased covariance-calibration sample.",
        outcomes="CLEAR match identities; false positive can include localization failure. Different GT match is not necessarily a proven physical identity error.",
        examples="Earliest available case per prespecified outcome category. Illustrative, not representative.",
        source_sha256=c.m.study.sha256(Path(__file__))))
    print("Saved labelled low-output diagnostics and",len(cases),"illustrative cases.")


if __name__=="__main__":main()

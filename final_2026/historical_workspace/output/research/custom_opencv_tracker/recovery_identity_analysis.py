"""Explain sequence-level identity differences through optimal ID assignments."""
import csv
import json
from pathlib import Path

import numpy as np

import all_scenes as study
from run import load_module, replace_once

ROOT=study.PROJECT/"all_scenes_results"
OUT=ROOT/"recovery_analysis"
SCENES={"MOT17-04-FRCNN":1050,"MOT17-10-FRCNN":654}
MODES=("adaptive","recover_gap1")


def identity_trace(source):
    anchor="        match_rows, match_cols = linear_sum_assignment(fn_mat + fp_mat)"
    return replace_once(source,anchor,anchor+"""
        self.observe_identity(match_rows, match_cols, potential_matches_count,
                              gt_id_count, tracker_id_count, num_gt_ids, num_tracker_ids)
""")


def main():
    dataset_class,metrics=study.evaluator_modules(study.EVALUATOR)
    module=load_module("trackeval.metrics.identity_recovery_audit",
                       study.EVALUATOR/"trackeval/metrics/identity.py",identity_trace)
    identity=module.Identity()
    cfg=dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(ROOT/"gt"),TRACKERS_FOLDER=str(ROOT/"trackers"),
               TRACKERS_TO_EVAL=list(MODES),BENCHMARK="MOT17",SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True,DO_PREPROC=True,SEQ_INFO=SCENES,PRINT_CONFIG=False)
    dataset=dataset_class(cfg)
    details=[];summaries=[];candidate_details=[]
    for scene in SCENES:
        for mode in MODES:
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(mode,scene),"pedestrian")
            gt_map={int(a):int(b) for ids,original in zip(data["gt_ids"],data["original_gt_ids"],strict=True)
                    for a,b in zip(ids,original,strict=True)}
            track_map={int(a):int(b) for ids,original in zip(data["tracker_ids"],data["original_tracker_ids"],strict=True)
                       for a,b in zip(ids,original,strict=True)}
            observed=[]
            def observe(rows,cols,potential,gcounts,tcounts,ng,nt):
                for i,j in zip(rows,cols,strict=True):
                    if i>=ng:continue
                    if scene=="MOT17-10-FRCNN" and gt_map[int(i)]==18:
                        ranked=np.argsort(-potential[i])[:5]
                        candidate_details.append(dict(scene=scene,mode=mode,gt_id=18,
                            tracks=[dict(track_id=track_map[int(k)],overlap_frames=int(potential[i,k]))
                                    for k in ranked if potential[i,k]>0]))
                    observed.append(dict(scene=scene,mode=mode,gt_id=gt_map[int(i)],
                                         assigned_track_id=track_map[int(j)] if j<nt else "",
                                         gt_frames=int(gcounts[i]),identity_true_positives=int(potential[i,j]) if j<nt else 0))
            identity.observe_identity=observe
            result=identity.eval_sequence(data)
            assert sum(r["identity_true_positives"] for r in observed)==result["IDTP"]
            details.extend(observed)
            summaries.append(dict(scene=scene,mode=mode,IDTP=int(result["IDTP"]),IDFP=int(result["IDFP"]),
                                  IDFN=int(result["IDFN"]),IDF1=100*float(result["IDF1"])))
    (OUT/"identity_candidates.json").write_text(json.dumps(candidate_details,indent=2)+"\n")
    study.write_rows(OUT/"identity_assignments.csv",details)
    study.write_rows(OUT/"identity_totals.csv",summaries)
    old={(r["scene"],r["gt_id"]):r for r in details if r["mode"]=="adaptive"}
    differences=[]
    for row in details:
        if row["mode"]!="recover_gap1":continue
        base=old[row["scene"],row["gt_id"]]
        differences.append(dict(scene=row["scene"],gt_id=row["gt_id"],
                                baseline_track_id=base["assigned_track_id"],recovery_track_id=row["assigned_track_id"],
                                baseline_IDTP=base["identity_true_positives"],recovery_IDTP=row["identity_true_positives"],
                                delta_IDTP=row["identity_true_positives"]-base["identity_true_positives"]))
    study.write_rows(OUT/"identity_changes.csv",differences)
    print(json.dumps(summaries,indent=2))
    print("Largest identity losses and gains")
    for scene in SCENES:
        rows=[r for r in differences if r["scene"]==scene]
        print(scene,"LOSSES",sorted(rows,key=lambda r:r["delta_IDTP"])[:3])
        print(scene,"GAINS",sorted(rows,key=lambda r:-r["delta_IDTP"])[:3])


if __name__=="__main__":
    main()

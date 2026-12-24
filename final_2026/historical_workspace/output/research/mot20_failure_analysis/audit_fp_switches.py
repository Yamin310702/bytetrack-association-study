"""Audit CLEAR false positives and identity switches without changing tracking."""
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("mot20_audit_helpers", Path(__file__).with_name("run.py"))
a = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = a
spec.loader.exec_module(a)


def main():
    infos = json.loads((a.ROOT / "input_inventory.json").read_text())
    dataset_class, metrics = a.study.evaluator_modules(a.study.EVALUATOR)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(a.ROOT / "gt"), TRACKERS_FOLDER=str(a.ROOT / "trackers"),
               TRACKERS_TO_EVAL=["recover_gap1"], BENCHMARK="MOT20", SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={i["name"]: i["frames"] for i in infos})
    dataset = dataset_class(cfg)
    summary, switches = [], []
    refs = {(r["sequence"], r["variant"]): r for r in csv.DictReader((a.ROOT / "metrics.csv").open())}
    for info in infos:
        scene = info["name"]
        data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("recover_gap1", scene), "pedestrian")
        matched, history = defaultdict(set), {}
        def observe(frame, tid, gid, iou, switched):
            matched[frame].add(tid)
            if switched:
                prev_frame, prev_tid = history[gid]
                col = int(np.flatnonzero(data["original_tracker_ids"][frame-1] == tid)[0])
                switches.append(dict(sequence=scene, frame=frame, gt_id=gid, previous_track=prev_tid,
                                     current_track=tid, frames_since_last_gt_match=frame-prev_frame,
                                     score=float(data["tracker_confidences"][frame-1][col]),
                                     other_gt_iou050=int((data["similarity_scores"][frame-1][:, col] >= .5).sum())-1))
            history[gid] = (frame, tid)
        metrics[0].observe_match = observe
        result = metrics[0].eval_sequence(data)
        counts = Counter()
        for t, ids in enumerate(data["original_tracker_ids"]):
            for j, tid in enumerate(ids):
                if int(tid) in matched[t+1]:
                    continue
                sim = data["similarity_scores"][t][:, j]
                best = float(sim.max()) if len(sim) else 0.
                reason = ("overlap_gt_iou050_but_unmatched" if best >= .5 else
                          "partial_overlap_iou010_to050" if best >= .1 else "no_gt_overlap_iou010")
                counts[reason] += 1
                counts["fp_high_score" if data["tracker_confidences"][t][j] >= .6 else "fp_low_score"] += 1
        assert sum(counts[k] for k in ("overlap_gt_iou050_but_unmatched", "partial_overlap_iou010_to050", "no_gt_overlap_iou010")) == int(result["CLR_FP"])
        assert int(result["CLR_FP"]) == int(refs[scene, "recover_gap1"]["FP"])
        local_switches = [s for s in switches if s["sequence"] == scene]
        assert len(local_switches) == int(refs[scene, "recover_gap1"]["IDSW"])
        counts.update(id_switches=len(local_switches),
                      switches_low_score=sum(s["score"] < .6 for s in local_switches),
                      switches_after_gap=sum(s["frames_since_last_gt_match"] > 1 for s in local_switches),
                      switches_with_other_gt_overlap=sum(s["other_gt_iou050"] > 0 for s in local_switches))
        summary.append(dict(sequence=scene, **counts))
        print(scene, dict(counts), flush=True)
    a.write(a.HERE / "fp_switch_summary.csv", summary)
    a.write(a.HERE / "identity_switch_events.csv", switches)


if __name__ == "__main__":
    main()

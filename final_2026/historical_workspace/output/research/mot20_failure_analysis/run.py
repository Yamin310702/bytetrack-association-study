"""Audit cached detector coverage and exact recovery-baseline false negatives.

This analysis lives outside custom_opencv_tracker to preserve its frozen code.
No detector/tracker parameter or original result file is changed.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "custom_opencv_tracker"
ROOT = PROJECT / "external_validation/results"
sys.path.insert(0, str(PROJECT))
import all_scenes as study
import tracker as original
sys.path.insert(0, str(PROJECT / "context_noise_study"))
from context_tracker import create_tracker, EVENTS


def ious(xywh, xyxy):
    if not len(xywh) or not len(xyxy):
        return np.zeros((len(xywh), len(xyxy)))
    a = np.c_[xywh[:, :2], xywh[:, :2] + xywh[:, 2:]]
    wh = np.maximum(np.minimum(a[:, None, 2:], xyxy[None, :, 2:]) -
                    np.maximum(a[:, None, :2], xyxy[None, :, :2]), 0)
    intersection = wh.prod(axis=2)
    return intersection / (xywh[:, 2:].prod(axis=1)[:, None] +
                            (xyxy[:, 2:] - xyxy[:, :2]).prod(axis=1)[None, :] - intersection)


def maximum_matching(similarity):
    """Maximum cardinality at IoU .50, then maximum total IoU."""
    if not similarity.size:
        return {}
    valid = similarity >= .50 - np.finfo(float).eps
    weight = valid * (min(similarity.shape) + 1 + similarity)
    rr, cc = linear_sum_assignment(-weight)
    return {int(r): int(c) for r, c in zip(rr, cc) if valid[r, c]}


def height_bin(h):
    return "<16" if h < 16 else "16-32" if h < 32 else "32-64" if h < 64 else ">=64"


def visibility_bin(v):
    return "<0.30" if v < .3 else "0.30-0.70" if v < .7 else ">=0.70"


def export_detections(infos):
    directory = HERE / "trackers/detector/data"
    directory.mkdir(parents=True, exist_ok=True)
    for info in infos:
        with np.load(ROOT / "cache" / (info["name"] + ".npz")) as cache:
            boxes, offsets = cache["boxes"], cache["offsets"]
        with (directory / (info["name"] + ".txt")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:]), 1):
                for j, (x, y, r, b, score) in enumerate(boxes[start:end], 1):
                    writer.writerow([frame, j, x, y, r-x, b-y, score, -1, -1, -1])
    link = HERE / "trackers/recover_gap1"
    if not link.exists():
        link.symlink_to(ROOT / "trackers/recover_gap1", target_is_directory=True)


def main():
    infos = json.loads((ROOT / "input_inventory.json").read_text())
    # Verify frozen code/model without importing or changing the experiment runner.
    frozen = json.loads((ROOT / "frozen_plan.json").read_text())
    for relative, digest in frozen["sources"].items():
        path = PROJECT / "models/object_detection_yolox_2022nov.onnx" if relative == "model" else PROJECT.parent / relative
        assert study.sha256(path) == digest, f"Frozen source differs: {path}"
    for info in infos:
        assert study.sha256(Path(info["gt"])) == info["gt_sha256"]
        metadata = json.loads((ROOT / "cache" / (info["name"] + ".json")).read_text())
        assert study.sha256(ROOT / "cache" / (info["name"] + ".npz")) == metadata["cache_sha256"]
    export_detections(infos)
    dataset_class, metrics = study.evaluator_modules(study.EVALUATOR)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(ROOT / "gt"), TRACKERS_FOLDER=str(HERE / "trackers"),
               TRACKERS_TO_EVAL=["detector", "recover_gap1"], BENCHMARK="MOT20",
               SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True, DO_PREPROC=True,
               SEQ_INFO={i["name"]: i["frames"] for i in infos}, PRINT_CONFIG=False)
    dataset = dataset_class(cfg)
    references = {(r["sequence"], r["variant"]): r for r in csv.DictReader((ROOT / "metrics.csv").open())}
    summaries, strata, reasons, examples = [], [], [], []
    for info in infos:
        scene = info["name"]
        det = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("detector", scene), "pedestrian")
        tracked = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("recover_gap1", scene), "pedestrian")
        matches = defaultdict(set)
        metrics[0].observe_match = lambda f, t, g, i, s: matches[f].add(g)
        clear = metrics[0].eval_sequence(tracked)
        for key, oldkey in (("CLR_FN", "FN"), ("CLR_FP", "FP"), ("IDSW", "IDSW"), ("Frag", "Frag")):
            assert int(clear[key]) == int(references[scene, "recover_gap1"][oldkey])
        with np.load(ROOT / "cache" / (scene + ".npz")) as cache:
            boxes, offsets = cache["boxes"], cache["offsets"]
        gt = np.loadtxt(info["gt"], delimiter=",", ndmin=2)
        gtlookup = {(int(r[0]), int(r[1])): r for r in gt if r[6] != 0 and r[7] == 1}
        tracker = create_tracker("base", info["fps"])
        total, bins, causes = Counter(), defaultdict(Counter), Counter()
        replay_rows = []
        EVENTS.clear()
        for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
            b = boxes[start:end]
            inputs = [original.Detection(d[:4], float(d[4])) for d in b]
            prior_high = {track.id: track.last_high for track in tracker.tracks}
            observations = tracker.update(inputs)
            used = {id(o.detection): o.stage for o in observations}
            for o in observations:
                x, y, r, bottom = o.detection.xyxy
                replay_rows.append([frame, o.track_id, x, y, r-x, bottom-y, o.detection.score, -1, -1, -1])
            t = frame - 1
            ids = det["original_gt_ids"][t]
            assert np.array_equal(ids, tracked["original_gt_ids"][t])
            rawsim = ious(det["gt_dets"][t], b[:, :4])
            sim = det["similarity_scores"][t]
            assignment = maximum_matching(sim)
            maximum = rawsim.max(axis=1) if len(b) else np.zeros(len(ids))
            keptmaximum = sim.max(axis=1) if sim.shape[1] else np.zeros(len(ids))
            scale = min(640/info["width"], 640/info["height"])
            for row, gid in enumerate(ids):
                gid = int(gid)
                record = gtlookup[frame, gid]
                candidate = maximum[row] >= .5 - np.finfo(float).eps
                covered = row in assignment
                hit = gid in matches[frame]
                high = bool(len(b) and np.any((rawsim[row] >= .5 - np.finfo(float).eps) & (b[:, 4] >= .6)))
                values = dict(gt=1, raw_candidate=int(candidate), detector_matched=int(covered),
                              tracker_matched=int(hit), high_candidate=int(high))
                total.update(values)
                for kind, value in (("network_height_px", height_bin(record[5]*scale)),
                                    ("visibility", visibility_bin(record[8]))):
                    bins[kind, value].update(values)
                if hit:
                    continue
                if not candidate:
                    cause = "no_cached_detection_iou050"
                elif keptmaximum[row] < .5 - np.finfo(float).eps:
                    cause = "candidate_removed_by_detector_ignore_preprocessing"
                elif not covered:
                    cause = "detector_one_to_one_competition"
                else:
                    j = int(det["original_tracker_ids"][t][assignment[row]]) - 1
                    detection = inputs[j]
                    if id(detection) in used:
                        cause = "detector_covered_but_output_assigned_elsewhere_or_preprocessed"
                    elif detection.score >= .6:
                        cause = "high_detection_started_tentative_track_no_output"
                    else:
                        recent, spatial, score_ok = [], [], []
                        for tid, (confirmed, last_seen) in tracker.frame_context.items():
                            if not confirmed:
                                continue
                            prediction = tracker.frame_predictions[tid]
                            wh = prediction[2:] - prediction[:2]
                            overlap = ious(np.r_[prediction[:2], wh][None], detection.xyxy[None])[0, 0]
                            if overlap >= .5:
                                spatial.append(tid)
                                if 1 <= frame-last_seen <= 2:
                                    recent.append(tid)
                                    floor = .15 if frame-prior_high[tid] >= 3 else .1
                                    if detection.score >= floor:
                                        score_ok.append(tid)
                        if not spatial:
                            cause = "low_detection_no_confirmed_prediction_iou050"
                        elif not recent:
                            cause = "low_detection_only_overlaps_tracks_outside_recovery_gap"
                        elif not score_ok:
                            cause = "low_detection_below_adaptive_score_floor"
                        else:
                            cause = "low_detection_competing_assignment_or_track_used_earlier"
                causes[cause] += 1
                if frame in (100, info["frames"]//2, info["frames"]-50) and len([e for e in examples if e["scene"] == scene]) < 12:
                    examples.append(dict(scene=scene, frame=frame, gt_id=gid, reason=cause,
                                         best_cached_iou=float(maximum[row]), network_height_px=float(record[5]*scale),
                                         visibility=float(record[8]), x=record[2], y=record[3], w=record[4], h=record[5]))
            if frame % 500 == 0:
                print(scene, frame, "/", info["frames"], flush=True)
        prior = np.loadtxt(ROOT / "trackers/recover_gap1/data" / (scene + ".txt"), delimiter=",", ndmin=2)
        assert np.array_equal(np.asarray(replay_rows), prior), "Diagnostic replay changed baseline"
        assert sum(causes.values()) == int(clear["CLR_FN"])
        total.update(fn=int(clear["CLR_FN"]), fp=int(clear["CLR_FP"]))
        summaries.append(dict(sequence=scene, **total, **causes))
        reasons.extend(dict(sequence=scene, reason=k, count=v, pct_of_fn=100*v/clear["CLR_FN"]) for k, v in causes.items())
        for (kind, value), counts in bins.items():
            strata.append(dict(sequence=scene, attribute=kind, bin=value, **counts,
                               detector_recall_pct=100*counts["detector_matched"]/counts["gt"],
                               tracker_recall_pct=100*counts["tracker_matched"]/counts["gt"]))
        print(scene, dict(total), "FN causes:", dict(causes), flush=True)
    keys = set().union(*(r.keys() for r in summaries)) - {"sequence"}
    combined = dict(sequence="COMBINED_SEQ", **{k: sum(r.get(k, 0) for r in summaries) for k in keys})
    summaries.append(combined)
    write(HERE / "summary.csv", summaries)
    write(HERE / "fn_reasons.csv", reasons)
    write(HERE / "stratified_recall.csv", strata)
    write(HERE / "examples.csv", examples)
    (HERE / "checks.json").write_text(json.dumps(dict(frozen_sources_unchanged=True,
        cache_and_gt_hashes_verified=True, reference_clear_metrics_identical=True,
        baseline_prediction_replays_identical=True, fn_partition_exact=True,
        scope="Descriptive analysis of cached score>=0.10 post-NMS person detections. Not a raw-network recall ceiling.",
        assignment="Detector uses framewise maximum-cardinality IoU>=0.50 matching. Tracker hits use original CLEAR temporal matching.",
        caveat="Detector and tracker ignore preprocessing can remove different candidates. Counterfactual FN causes are diagnostic categories, not additive causal effects.",
        detector_box_reuse="Per-frame detector IDs are only for preprocessing, never identity evaluation."), indent=2))
    print("COMBINED:", combined)


def write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

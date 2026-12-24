"""Audit recovery events and exact CLEAR fragmentation changes in all seven scenes."""
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from tracker import Detection, Tracker, measurement
import all_scenes as study
from run import load_module, replace_once

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "all_scenes_results"
OUT = ROOT / "recovery_analysis"
MODES = ("adaptive", "recover_gap1")


def trace_clear(source):
    match_anchor = "            res['IDSW'] += np.sum(is_idsw)"
    source = replace_once(source, match_anchor, match_anchor + """
            for i, j, switched in zip(match_rows, match_cols, is_idsw):
                self.observe_match(t + 1, int(data['original_tracker_ids'][t][j]),
                                   int(data['original_gt_ids'][t][i]), float(similarity[i, j]), bool(switched))
""")
    frag_anchor = "            gt_frag_count += np.logical_and(not_previously_tracked, currently_tracked)"
    return replace_once(source, frag_anchor, """
            resumed = np.logical_and(not_previously_tracked, currently_tracked)
            for gt_id in np.where(resumed & (gt_frag_count > 0))[0]:
                self.observe_fragment(t + 1, self.original_gt_map[int(gt_id)])
""" + frag_anchor)


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / "metrics.csv").open() as stream:
        references = {(r["sequence"], r["variant"]): r for r in csv.DictReader(stream)}
    infos = [study.scene_info(Path("/Users/yaminmyataung/Downloads/MOT17/train"), n, None)
             for n in study.SCENE_NUMBERS]
    dataset_class, metrics = study.evaluator_modules(study.EVALUATOR)
    metrics = list(metrics)
    clear_module = load_module("trackeval.metrics.clear_recovery_audit",
                               study.EVALUATOR / "trackeval/metrics/clear.py", trace_clear)
    metrics[0] = clear_module.CLEAR()
    config = dataset_class.get_default_dataset_config()
    config.update(GT_FOLDER=str(ROOT / "gt"), TRACKERS_FOLDER=str(ROOT / "trackers"),
                  TRACKERS_TO_EVAL=list(MODES), BENCHMARK="MOT17", SPLIT_TO_EVAL="train",
                  SKIP_SPLIT_FOL=True, DO_PREPROC=True,
                  SEQ_INFO={i["name"]: i["frames"] for i in infos}, PRINT_CONFIG=False)
    dataset = dataset_class(config)
    evaluated, fragments, checked = {}, {}, {}
    for info in infos:
        scene = info["name"]
        for mode in MODES:
            raw = dataset.get_raw_seq_data(mode, scene)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            matches, frag_events = {}, set()
            metrics[0].original_gt_map = {
                int(new): int(old)
                for remapped, original in zip(data["gt_ids"], data["original_gt_ids"], strict=True)
                for new, old in zip(remapped, original, strict=True)}
            metrics[0].observe_match = lambda frame, track, gt, iou, switch: matches.update({
                (frame, track): (gt, iou, switch)})
            metrics[0].observe_fragment = lambda frame, gt: frag_events.add((frame, gt))
            results = {m.get_name(): m.eval_sequence(data) for m in metrics}
            clear, identity, hota = (results[k] for k in ("CLEAR", "Identity", "HOTA"))
            row = dict(FP=int(clear["CLR_FP"]), FN=int(clear["CLR_FN"]), IDSW=int(clear["IDSW"]),
                       Frag=int(clear["Frag"]), IDF1=100*float(identity["IDF1"]),
                       HOTA=100*float(np.mean(hota["HOTA"])))
            assert len(frag_events) == row["Frag"]
            assert all(abs(row[k] - float(references[scene, mode][k])) < 1e-8 for k in row)
            checked[f"{scene}/{mode}"] = True
            labels = {}
            for f, original_ids in enumerate(raw["tracker_ids"], 1):
                retained = set(data["original_tracker_ids"][f-1])
                for tid in original_ids:
                    match = matches.get((f, int(tid)))
                    labels[f, int(tid)] = (
                        "ignored" if tid not in retained else "TP" if match else "FP", match)
            evaluated[scene, mode] = (matches, labels)
            fragments[scene, mode] = frag_events
        print(scene, "matches and fragmentation counts reproduced", flush=True)

    recovery_rows, paired_rows, fragment_rows = [], [], []
    for info in infos:
        scene = info["name"]
        with np.load(ROOT / "cache" / f"{scene}.npz") as cache:
            boxes, offsets = cache["boxes"], cache["offsets"]
        tracker = Tracker("adaptive", buffer=info["fps"], low_recovery_gap=1)
        replay = []
        for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
            previous = {t.id: (t.last_seen, t.last_high) for t in tracker.tracks}
            observations = tracker.update([Detection(d[:4], float(d[4])) for d in boxes[start:end]])
            for o in observations:
                x, y, right, bottom = o.detection.xyxy
                replay.append([frame, o.track_id, x, y, right-x, bottom-y, o.detection.score, -1, -1, -1])
                if o.stage != "recovery":
                    continue
                track = next(t for t in tracker.tracks if t.id == o.track_id)
                state = track.filter.statePre[:, 0]
                cx, cy, w, h = state[:4]
                predicted = np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
                overlap = np.maximum(np.minimum(predicted[2:], o.detection.xyxy[2:])
                                     - np.maximum(predicted[:2], o.detection.xyxy[:2]), 0).prod()
                union = np.prod(predicted[2:]-predicted[:2]) + np.prod(o.detection.xyxy[2:]-o.detection.xyxy[:2]) - overlap
                innovation = measurement(o.detection.xyxy)[:2] - state[:2]
                covariance = track.filter.errorCovPre[:2, :2] + track.filter.measurementNoiseCov[:2, :2]
                d2 = float(innovation @ np.linalg.solve(covariance, innovation))
                label, match = evaluated[scene, "recover_gap1"][1][frame, o.track_id]
                gt_id = match[0] if match else ""
                old_matches = evaluated[scene, "adaptive"][0]
                baseline_track = next((tid for (f, tid), m in old_matches.items()
                                       if f == frame and match and m[0] == gt_id), None)
                future = [
                    f for (f, tid), m in evaluated[scene, "recover_gap1"][0].items()
                    if f >= frame and tid == o.track_id and match and m[0] == gt_id]
                streak = 0
                while frame + streak in future:
                    streak += 1
                last_seen, last_high = previous[o.track_id]
                recovery_rows.append(dict(
                    scene=scene, frame=frame, track_id=o.track_id, score=o.detection.score,
                    frames_since_high=frame-last_high, missed_frames=frame-last_seen-1,
                    association_iou=float(overlap/union), squared_position_mahalanobis=d2,
                    outcome=label, gt_id=gt_id, gt_iou=match[1] if match else "",
                    id_switch=match[2] if match else "",
                    baseline_gt_matched=baseline_track is not None,
                    baseline_gt_track_id=baseline_track if baseline_track is not None else "",
                    subsequent_same_gt_match_streak=streak))
        saved = np.loadtxt(ROOT / "trackers/recover_gap1/data" / f"{scene}.txt", delimiter=",")
        assert np.array_equal(np.asarray(replay), saved)
        a, b = (evaluated[scene, mode][0] for mode in MODES)
        base_gt = {(f, m[0]): tid for (f, tid), m in a.items()}
        recovered_gt = {(f, m[0]): tid for (f, tid), m in b.items()}
        for change, keys in (("gained", recovered_gt.keys()-base_gt.keys()),
                             ("lost", base_gt.keys()-recovered_gt.keys())):
            paired_rows.extend(dict(scene=scene, change=change, frame=f, gt_id=g)
                               for f, g in sorted(keys))
        original_frags, new_frags = (fragments[scene, mode] for mode in MODES)
        for change, keys in (("added", new_frags-original_frags),
                             ("removed", original_frags-new_frags)):
            fragment_rows.extend(dict(scene=scene, change=change, frame=f, gt_id=g)
                                 for f, g in sorted(keys))

    study.write_rows(OUT / "recovery_events.csv", recovery_rows)
    study.write_rows(OUT / "paired_coverage.csv", paired_rows)
    study.write_rows(OUT / "fragment_changes.csv", fragment_rows)
    summaries = []
    for name in [i["name"] for i in infos] + ["ALL_SCENES"]:
        subset = [r for r in recovery_rows if name == "ALL_SCENES" or r["scene"] == name]
        counts = Counter(r["outcome"] for r in subset)
        pair = Counter(r["change"] for r in paired_rows if name == "ALL_SCENES" or r["scene"] == name)
        frag = Counter(r["change"] for r in fragment_rows if name == "ALL_SCENES" or r["scene"] == name)
        summaries.append(dict(
            scene=name, recovery_events=len(subset), TP=counts["TP"], FP=counts["FP"], ignored=counts["ignored"],
            new_gt_matches_at_recovery=sum(r["outcome"]=="TP" and not r["baseline_gt_matched"] for r in subset),
            tp_followed_by_1_frame_only=sum(r["outcome"]=="TP" and r["subsequent_same_gt_match_streak"]==1 for r in subset),
            gained_gt_frames=pair["gained"], lost_gt_frames=pair["lost"],
            added_frag_events=frag["added"], removed_frag_events=frag["removed"]))
    study.write_rows(OUT / "summary.csv", summaries)
    (OUT / "checks.json").write_text(json.dumps(dict(
        baseline_metric_rows_matched=checked, recovery_prediction_replays_exact=7,
        fragmentation_counts_match_clear=True, missed_frames_rule=1), indent=2)+"\n")
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()

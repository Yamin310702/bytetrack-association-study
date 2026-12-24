"""Split the 320,155 low-score/no-confirmed-overlap misses using past CLEAR links.

GT is used only for offline diagnosis. It never controls tracker decisions.
"""
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("mot20_support_helpers", Path(__file__).with_name("run.py"))
a = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = a
spec.loader.exec_module(a)
OUT = a.HERE / "support_study"


def history_category(gid, history, owner, context, frame, high_seen):
    """Use prior-frame evidence only. A CLEAR link is not perfect identity truth."""
    linked = history.get(gid, set())
    if not linked:
        return ("no_prior_clear_link_no_high_candidate_history" if gid not in high_seen
                else "no_prior_clear_link_despite_high_candidate_history"), []
    owned = [tid for tid in linked if owner.get(tid) == gid]
    if not owned:
        return "all_previous_track_links_reassigned_to_other_gt", []
    alive = [tid for tid in owned if tid in context and context[tid][0]]
    if not alive:
        return "previously_linked_tracks_no_longer_retained", []
    recent = [tid for tid in alive if 1 <= frame-context[tid][1] <= 2]
    if not recent:
        return "retained_linked_tracks_outside_low_recovery_gap", alive
    return "retained_recent_linked_prediction_misses_iou_gate", recent


def controls():
    assert history_category(1, {}, {}, {}, 5, set())[0].startswith("no_prior_clear_link_no_high")
    assert history_category(1, {}, {}, {}, 5, {1})[0].startswith("no_prior_clear_link_despite")
    assert history_category(1, {1: {10}}, {10: 2}, {}, 5, set())[0].startswith("all_previous")
    assert history_category(1, {1: {10}}, {10: 1}, {}, 5, set())[0].startswith("previously_linked")
    assert history_category(1, {1: {10}}, {10: 1}, {10: (True, 1)}, 5, set())[0].startswith("retained_linked")
    assert history_category(1, {1: {10}}, {10: 1}, {10: (True, 4)}, 5, set())[0].startswith("retained_recent")


def main():
    controls()
    OUT.mkdir(exist_ok=True)
    infos = json.loads((a.ROOT / "input_inventory.json").read_text())
    frozen = json.loads((a.ROOT / "frozen_plan.json").read_text())
    for relative, digest in frozen["sources"].items():
        path = a.PROJECT / "models/object_detection_yolox_2022nov.onnx" if relative == "model" else a.PROJECT.parent / relative
        assert a.study.sha256(path) == digest, f"Frozen file changed: {path}"
    plan = dict(target="Exact low_detection_no_confirmed_prediction_iou050 category from previous FN audit",
                expected_count=320155, baseline="recover_gap1", parameter_changes=False,
                gt_use="Offline diagnosis only, no GT passed to tracker. History uses only earlier frames.",
                linkage="Track last assigned GT and GT historical track IDs from official CLEAR matches.",
                categories="History absent (with/without prior high candidate), links reassigned, expired, retained outside gap, recent prediction misses gate.",
                caution="No prior CLEAR link does not prove no confirmed physical-person track ever existed. Links can be incorrect.",
                spatial_probe="Current prediction vs last observed detection on the same live linked tracks; hypothetical geometric gate only, not a tracking intervention.",
                script_sha256=a.study.sha256(Path(__file__)))
    a.study.save_json(OUT / "plan.json", plan)
    a.export_detections(infos)
    dataset_class, metrics = a.study.evaluator_modules(a.study.EVALUATOR)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(a.ROOT / "gt"), TRACKERS_FOLDER=str(a.HERE / "trackers"),
               TRACKERS_TO_EVAL=["detector", "recover_gap1"], BENCHMARK="MOT20",
               SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True, DO_PREPROC=True,
               SEQ_INFO={i["name"]: i["frames"] for i in infos}, PRINT_CONFIG=False)
    dataset = dataset_class(cfg)
    refs = {r["sequence"]: r for r in csv.DictReader((a.HERE / "summary.csv").open())}
    summaries, rows = [], []
    fields = ["sequence", "frame", "gt_id", "reason", "score", "last_gt_match_frame",
              "had_prior_two_consecutive_high_candidates", "has_current_high_candidate",
              "tentative_prediction_overlap", "best_linked_prediction_iou", "best_linked_last_box_iou",
              "best_linked_track", "frames_since_linked_track_observed", "last_box_would_pass_spatial_gate"]
    checks = {}
    with (OUT / "events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for info in infos:
            scene = info["name"]
            assert a.study.sha256(Path(info["gt"])) == info["gt_sha256"]
            cache_path = a.ROOT / "cache" / (scene + ".npz")
            metadata = json.loads(cache_path.with_suffix(".json").read_text())
            assert a.study.sha256(cache_path) == metadata["cache_sha256"]
            detector = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("detector", scene), "pedestrian")
            tracked = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("recover_gap1", scene), "pedestrian")
            matched = defaultdict(dict)
            metrics[0].observe_match = lambda f, t, g, i, s: matched[f].__setitem__(g, t)
            clear = metrics[0].eval_sequence(tracked)
            assert int(clear["CLR_FN"]) == int(refs[scene]["fn"])
            with np.load(cache_path) as cache:
                boxes, offsets = cache["boxes"], cache["offsets"]
            tracker = a.create_tracker("base", info["fps"])
            history, owner, last_gt_match = defaultdict(set), {}, {}
            high_seen, two_high, last_high = set(), set(), {}
            last_box = {}
            counts, details = Counter(), Counter()
            replay = []
            for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
                b = boxes[start:end]
                inputs = [a.original.Detection(d[:4], float(d[4])) for d in b]
                a.EVENTS.clear()
                obs = tracker.update(inputs)
                emitted = {id(o.detection) for o in obs}
                context, predictions = tracker.frame_context, tracker.frame_predictions
                t = frame-1
                gtids = detector["original_gt_ids"][t]
                assert np.array_equal(gtids, tracked["original_gt_ids"][t])
                rawsim = a.ious(detector["gt_dets"][t], b[:, :4])
                chosen = a.maximum_matching(detector["similarity_scores"][t])
                high_now = set(int(gtids[r]) for r in range(len(gtids))
                               if len(b) and np.any((rawsim[r] >= .5-np.finfo(float).eps) & (b[:, 4] >= .6)))
                selected = []
                for r, c in chosen.items():
                    gid = int(gtids[r])
                    j = int(detector["original_tracker_ids"][t][c])-1
                    if gid not in matched[frame] and b[j, 4] < .6 and id(inputs[j]) not in emitted:
                        selected.append((r, j, gid))
                confirmed = [tid for tid, (confirmed, _) in context.items() if confirmed]
                tentative = [tid for tid, (confirmed, _) in context.items() if not confirmed]
                if selected and confirmed:
                    overlaps = a.original.iou_matrix(np.stack([predictions[tid] for tid in confirmed]),
                                                     np.stack([inputs[j].xyxy for _, j, _ in selected]))
                    passes = np.any(overlaps >= .5, axis=0)
                else:
                    passes = np.zeros(len(selected), dtype=bool)
                for k, (_, j, gid) in enumerate(selected):
                    if passes[k]:
                        continue
                    reason, linked = history_category(gid, history, owner, context, frame, high_seen)
                    counts[reason] += 1
                    detection = inputs[j]
                    prediction_iou = old_iou = 0.
                    best_tid, age, stationary_pass = None, None, False
                    if linked:
                        pred = a.original.iou_matrix(np.stack([predictions[tid] for tid in linked]), detection.xyxy[None])[:, 0]
                        old = a.original.iou_matrix(np.stack([last_box[tid] for tid in linked]), detection.xyxy[None])[:, 0]
                        best = int(pred.argmax())
                        prediction_iou, old_iou = float(pred[best]), float(old.max())
                        best_tid = linked[best]
                        age = frame-context[best_tid][1]
                        # Same eligible set; this is geometry, not a second tracker run.
                        stationary_pass = bool(np.any(old >= .5))
                    tentative_overlap = bool(tentative and np.any(a.original.iou_matrix(
                        np.stack([predictions[tid] for tid in tentative]), detection.xyxy[None]) >= .5))
                    details["tentative_overlap"] += tentative_overlap
                    details["prior_two_high_candidates"] += gid in two_high
                    details["current_high_candidate"] += gid in high_now
                    if reason == "retained_recent_linked_prediction_misses_iou_gate":
                        details["recent_prediction_miss_last_box_would_pass"] += stationary_pass
                    writer.writerow(dict(sequence=scene, frame=frame, gt_id=gid, reason=reason,
                        score=detection.score, last_gt_match_frame=last_gt_match.get(gid),
                        had_prior_two_consecutive_high_candidates=gid in two_high,
                        has_current_high_candidate=gid in high_now, tentative_prediction_overlap=tentative_overlap,
                        best_linked_prediction_iou=prediction_iou, best_linked_last_box_iou=old_iou,
                        best_linked_track=best_tid, frames_since_linked_track_observed=age,
                        last_box_would_pass_spatial_gate=stationary_pass))
                # Record current outputs and GT links only after classifying this frame.
                for o in obs:
                    last_box[o.track_id] = o.detection.xyxy.copy()
                    x, y, r, bottom = o.detection.xyxy
                    replay.append([frame, o.track_id, x, y, r-x, bottom-y, o.detection.score, -1, -1, -1])
                for gid, tid in matched[frame].items():
                    history[gid].add(tid)
                    owner[tid] = gid
                    last_gt_match[gid] = frame
                for gid in high_now:
                    if last_high.get(gid) == frame-1:
                        two_high.add(gid)
                    last_high[gid] = frame
                high_seen.update(high_now)
                if frame % 500 == 0:
                    print(scene, frame, "/", info["frames"], flush=True)
            expected = int(refs[scene]["low_detection_no_confirmed_prediction_iou050"])
            assert sum(counts.values()) == expected, (scene, sum(counts.values()), expected)
            prior = np.loadtxt(a.ROOT / "trackers/recover_gap1/data" / (scene+".txt"), delimiter=",", ndmin=2)
            assert np.array_equal(np.asarray(replay), prior), scene
            checks[scene] = dict(target_count_exact=True, baseline_predictions_identical=True, count=expected)
            summaries.append(dict(sequence=scene, target_count=expected, **counts, **details))
            rows.extend(dict(sequence=scene, reason=key, count=value, pct_of_target=100*value/expected)
                        for key, value in counts.items())
            print(scene, dict(counts), dict(details), flush=True)
    all_keys = set().union(*(r.keys() for r in summaries)) - {"sequence"}
    combined = dict(sequence="COMBINED_SEQ", **{key: sum(r.get(key, 0) for r in summaries) for key in all_keys})
    assert combined["target_count"] == 320155
    summaries.append(combined)
    a.write(OUT / "summary.csv", summaries)
    a.write(OUT / "categories.csv", rows)
    a.study.save_json(OUT / "checks.json", dict(software_controls_passed=True, scene_checks=checks,
                      frozen_sources_verified=True, baseline_parameters_unchanged=True,
                      history_uses_only_prior_frames=True, target_count=320155))
    print("COMBINED:", combined, flush=True)


if __name__ == "__main__":
    main()

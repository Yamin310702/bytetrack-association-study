"""Replay the pinned ByteTrack tracker and audit second-stage matches with pinned TrackEval."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch


VARIANTS = {
    "full_bytetrack": 0.10,
    "floor_0.15": 0.15,
    "floor_0.20": 0.20,
    "floor_0.30": 0.30,
    "high_only": None,
}
BYTE_REVISION = "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"
EVAL_REVISION = "12c8791b303e0a0b50f753af204249e622d0281a"
METRICS = ("MOTA", "IDF1", "HOTA", "IDSW", "FP", "FN")
OUTCOMES = ("same_gt_as_previous_frame", "different_gt_from_previous_frame",
            "matched_without_previous_frame_gt", "clear_false_positive",
            "removed_in_preprocessing", "filtered_before_export")


def namespace(name, path):
    package = ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected exactly one upstream anchor: {before!r}")
    return source.replace(before, after, 1)


def load_module(name, path, patch=lambda code: code):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    code = re.sub(r"np\.(float|int|bool)\b", r"\1", path.read_text())
    exec(compile(patch(code), str(path), "exec"), module.__dict__)
    return module


def tracker_modules(root):
    package = root / "yolox"
    namespace("yolox", package)
    namespace("yolox.tracker", package / "tracker")
    for name in ("kalman_filter", "basetrack", "matching"):
        load_module(f"yolox.tracker.{name}", package / "tracker" / f"{name}.py")

    def patch(code):
        code = replace_once(code, "inds_low = scores > 0.1",
                            "inds_low = scores > self.stage2_score_floor")
        line = "matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)"
        return replace_once(code, line, line + """
        if self.stage2_log is not None:
            for row, col in matches:
                self.stage2_log(self.frame_id, r_tracked_stracks[row], detections_second[col], dists[row, col])""")

    tracker = load_module("yolox.tracker.byte_tracker", package / "tracker" / "byte_tracker.py", patch)
    return tracker.BYTETracker, tracker.BaseTrack


def evaluator_modules(root):
    package = root / "trackeval"
    for subpackage in ("", "datasets", "metrics"):
        name = f"trackeval.{subpackage}" if subpackage else "trackeval"
        namespace(name, package / subpackage)

    def trace_ids(code):
        line = "        # Re-label IDs such that there are no empty IDs"
        return replace_once(code, line, """
        data['original_gt_ids'] = data['gt_ids'].copy()
        data['original_tracker_ids'] = data['tracker_ids'].copy()
""" + line)

    def trace_matches(code):
        line = "            res['IDSW'] += np.sum(is_idsw)"
        return replace_once(code, line, line + """
            if getattr(self, 'observe_match', None) is not None:
                for i, j, switched in zip(match_rows, match_cols, is_idsw):
                    self.observe_match(t + 1, int(data['original_tracker_ids'][t][j]),
                                       int(data['original_gt_ids'][t][i]), float(similarity[i, j]), bool(switched))
""")

    dataset = load_module("trackeval.datasets.mot_challenge_2d_box",
                          package / "datasets/mot_challenge_2d_box.py", trace_ids)
    metrics = [
        load_module(f"trackeval.metrics.{name}", package / "metrics" / f"{name}.py", patch)
        for name, patch in (("clear", trace_matches), ("hota", lambda c: c), ("identity", lambda c: c))
    ]
    return dataset.MotChallenge2DBox, (metrics[0].CLEAR(), metrics[1].HOTA(), metrics[2].Identity())


def replay(args, split, env, cache_info, tracker_class, base_track):
    predictions = args.work / "trackers"
    stage2 = {}
    checks = {}
    for scene, info in split.items():
        cache = args.input / "cache" / f"{scene}.npz"
        assert hashlib.sha256(cache.read_bytes()).hexdigest() == cache_info[scene]["cache_sha256"]
        with np.load(cache, allow_pickle=False) as saved:
            boxes, offsets = saved["boxes"], saved["offsets"]
        assert boxes.dtype == np.float32 and boxes.shape[1] == 7
        assert np.isfinite(boxes).all() and np.all(np.diff(offsets) >= 0)
        assert len(offsets) == info["validation_frames"] + 1 and offsets[0] == 0 and offsets[-1] == len(boxes)
        stage2[scene] = []

        def observed(frame, track, detection, cost):
            stage2[scene].append({
                "sequence": scene, "validation_frame": frame,
                "original_frame": info["first_original_frame"] + frame - 1,
                "track_id": int(track.track_id), "score": float(detection.score),
                "association_iou": float(1 - cost),
                **dict(zip(("x1", "y1", "x2", "y2"), map(float, detection.tlbr))),
            })

        for variant, floor in VARIANTS.items():
            base_track._count = 0
            tracker = tracker_class(SimpleNamespace(**env["shared_settings"][scene]))
            tracker.stage2_score_floor = floor if floor is not None else tracker.args.track_thresh
            tracker.stage2_log = observed if variant == "full_bytetrack" else None
            path = predictions / variant / "data" / f"{scene}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                for frame in range(1, len(offsets)):
                    dets = torch.from_numpy(boxes[offsets[frame - 1]:offsets[frame]].copy())
                    tracks = tracker.update(dets, [info["height"], info["width"]], [800, 1440])
                    for track in tracks:
                        x, y, w, h = track.tlwh
                        if w * h > 100 and h > 0 and w / h <= 1.6:
                            writer.writerow([frame, track.track_id, f"{x:.2f}", f"{y:.2f}", f"{w:.2f}",
                                             f"{h:.2f}", f"{track.score:.2f}", -1, -1, -1])
            assert tracker.frame_id == info["validation_frames"]
            if variant in ("full_bytetrack", "high_only"):
                reference = args.input / "trackers" / variant / "data" / f"{scene}.txt"
                checks[f"{scene}/{variant}"] = path.read_bytes() == reference.read_bytes()
                assert checks[f"{scene}/{variant}"], f"Replay differs from saved control: {scene}/{variant}"
        print(scene, "prediction controls match", flush=True)
    return predictions, stage2, checks


def mark_stage2(rows, raw, data, gt_path, clear_matches):
    gt_rows = np.loadtxt(gt_path, delimiter=",", ndmin=2)
    visibility = {(int(row[0]), int(row[1])): float(row[8]) for row in gt_rows}
    raw_ids = [set(ids) for ids in raw["tracker_ids"]]
    evaluated_ids = [set(ids) for ids in data["original_tracker_ids"]]
    for row in rows:
        frame, track_id = row["validation_frame"], row["track_id"]
        match = clear_matches.get((frame, track_id))
        prior = clear_matches.get((frame - 1, track_id))
        if track_id not in raw_ids[frame - 1]:
            outcome = "filtered_before_export"
        elif track_id not in evaluated_ids[frame - 1]:
            outcome = "removed_in_preprocessing"
        elif match is None:
            outcome = "clear_false_positive"
        elif prior is None:
            outcome = "matched_without_previous_frame_gt"
        elif match[0] == prior[0]:
            outcome = "same_gt_as_previous_frame"
        else:
            outcome = "different_gt_from_previous_frame"
        row.update(outcome=outcome, gt_id=match[0] if match else None,
                   gt_iou=match[1] if match else None, clear_id_switch=match[2] if match else None,
                   gt_visibility=visibility[(frame, match[0])] if match else None,
                   previous_frame_gt_id=prior[0] if prior else None)


def evaluate(args, split, predictions, stages, dataset_class, metrics):
    config = dataset_class.get_default_dataset_config()
    config.update(GT_FOLDER=str(args.input / "gt"), TRACKERS_FOLDER=str(predictions),
                  TRACKERS_TO_EVAL=list(VARIANTS), BENCHMARK="MOT17", SPLIT_TO_EVAL="train",
                  SKIP_SPLIT_FOL=True, SEQ_INFO={k: v["validation_frames"] for k, v in split.items()},
                  DO_PREPROC=True, PRINT_CONFIG=False)
    dataset = dataset_class(config)
    output = []
    references = {}
    with (args.input / "comparison.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            references[(row["variant"], row["sequence"])] = row
    metric_checks = {}
    low_vis_count = None
    for variant in VARIANTS:
        by_metric = {metric.get_name(): {} for metric in metrics}
        low_vis_total, low_vis_matched = 0, 0
        for scene in split:
            raw = dataset.get_raw_seq_data(variant, scene)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            frame_matches = {}

            def observe(frame, track, gt, iou, switched):
                frame_matches[(frame, track)] = (gt, iou, switched)

            metrics[0].observe_match = observe
            for metric in metrics:
                by_metric[metric.get_name()][scene] = metric.eval_sequence(data)
            gt_path = args.input / "gt" / scene / "gt/gt.txt"
            if variant == "full_bytetrack":
                mark_stage2(stages[scene], raw, data, gt_path, frame_matches)
            gt_rows = np.loadtxt(gt_path, delimiter=",", ndmin=2)
            # Count the below-30%-visible ground-truth boxes covered by CLEAR matches.
            low = {(int(r[0]), int(r[1])) for r in gt_rows if r[6] != 0 and r[7] == 1 and r[8] < 0.30}
            matched_low = sum((frame, gt) in low for (frame, _), (gt, _, _) in frame_matches.items())
            low_vis_total += len(low)
            low_vis_matched += matched_low
            output.append(metric_row(scene, variant, by_metric, len(low), matched_low))
        if low_vis_count is None:
            low_vis_count = low_vis_total
        assert low_vis_total == low_vis_count
        for metric in metrics:
            result = by_metric[metric.get_name()]
            result["COMBINED_SEQ"] = metric.combine_sequences(result)
        output.append(metric_row("COMBINED_SEQ", variant, by_metric, low_vis_total, low_vis_matched))

    for row in output:
        key = (row["variant"], row["sequence"])
        if key in references and (key[1] != "COMBINED_SEQ" or len(split) == 7):
            reference = references[key]
            agrees = all(abs(float(reference[m]) - row[m]) < 1e-6 for m in METRICS)
            metric_checks["/".join(key)] = agrees
            assert agrees, f"TrackEval control differs: {key}"
    return output, metric_checks


def metric_row(scene, variant, values, low_total, low_matched):
    clear = values["CLEAR"][scene]
    identity = values["Identity"][scene]
    hota = values["HOTA"][scene]
    return {"sequence": scene, "variant": variant,
            "stage2_score_floor": VARIANTS[variant], "MOTA": 100 * float(clear["MOTA"]),
            "IDF1": 100 * float(identity["IDF1"]), "HOTA": 100 * float(np.mean(hota["HOTA"])),
            "IDSW": int(clear["IDSW"]), "FP": int(clear["CLR_FP"]), "FN": int(clear["CLR_FN"]),
            "low_visibility_gt": low_total, "low_visibility_matched": low_matched,
            "low_visibility_recall_pct": 100 * low_matched / low_total if low_total else None}


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_archive(args, scenes, stages):
    counts = {}
    with ZipFile(args.trace_archive) as archive:
        for scene in scenes:
            selected = {}
            with archive.open(f"diagnostics/full_bytetrack/{scene}_candidates.csv") as raw:
                import io
                for row in csv.DictReader(io.TextIOWrapper(raw)):
                    if row["applied_selected"] == "True":
                        key = (int(row["validation_frame"]), int(row["track_id"]))
                        assert key not in selected and row["raw_selected"] == "True"
                        selected[key] = row
            assert len(selected) == len(stages[scene])
            for row in stages[scene]:
                old = selected.pop((row["validation_frame"], row["track_id"]))
                for new_field, old_field, atol in (
                    ("score", "detection_score", 1e-6), ("association_iou", "iou", 1e-6),
                    ("x1", "x1", 2e-4), ("y1", "y1", 2e-4), ("x2", "x2", 2e-4), ("y2", "y2", 2e-4),
                ):
                    assert abs(float(old[old_field]) - row[new_field]) <= atol, (scene, row, old)
            assert not selected
            counts[scene] = len(stages[scene])
    return counts


def summarize(stages):
    groups = []
    for scene in (*stages, "ALL_SEQUENCES"):
        rows = [r for records in stages.values() for r in records] if scene == "ALL_SEQUENCES" else stages[scene]
        by_score = {"all_scores": rows}
        for lo, hi in zip((0.10, 0.15, 0.20, 0.30), (0.15, 0.20, 0.30, 0.60)):
            # Tracker scores are float32 products. Match NumPy's float32 scalar threshold semantics.
            by_score[f"({lo:.2f},{hi:.2f}]"] = [r for r in rows if float(np.float32(lo)) < r["score"] <= float(np.float32(hi))]
        assert sum(len(group) for band, group in by_score.items() if band != "all_scores") == len(rows)
        for score_band, group in by_score.items():
            counts = Counter(r["outcome"] for r in group)
            assert sum(counts[key] for key in OUTCOMES) == len(group)
            groups.append({"sequence": scene, "score_band": score_band, "stage2_matches": len(group),
                           **{key: counts[key] for key in OUTCOMES},
                           "clear_id_switches": sum(r["clear_id_switch"] is True for r in group)})
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "trace_archive", "bytetrack", "trackeval", "work", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", help="Sequence numbers for smoke runs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = json.loads((args.input / "environment.json").read_text())
    assert env["byte_revision"] == BYTE_REVISION and env["trackeval_revision"] == EVAL_REVISION
    split = json.loads((args.input / "split_info.json").read_text())
    if args.scenes:
        scenes = {f"MOT17-{n}-FRCNN" for n in args.scenes}
        assert scenes.issubset(split)
        split = {k: v for k, v in split.items() if k in scenes}
    caches = json.loads((args.input / "cache_info.json").read_text())
    tracker, base = tracker_modules(args.bytetrack)
    dataset, metrics = evaluator_modules(args.trackeval)
    predictions, stages, prediction_checks = replay(args, split, env, caches, tracker, base)
    trace_counts = verify_archive(args, split, stages)
    results, metric_checks = evaluate(args, split, predictions, stages, dataset, metrics)
    write_rows(args.output / "score_floor_sweep.csv", results)
    write_rows(args.output / "stage2_matches.csv", [r for records in stages.values() for r in records])
    write_rows(args.output / "stage2_match_summary.csv", summarize(stages))
    checks = {"frames": sum(v["validation_frames"] for v in split.values()), "cache_hashes_matched": len(caches.keys() & split.keys()),
              "predictions_byte_identical": prediction_checks, "metric_rows_matched": metric_checks,
              "archived_stage2_events_matched": trace_counts}
    (args.output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    for row in results:
        if row["sequence"] == "COMBINED_SEQ":
            print(row)


if __name__ == "__main__":
    main()

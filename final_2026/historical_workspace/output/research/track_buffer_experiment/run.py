"""Measure lost-track retention under fixed detector and matching settings."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2_score_experiment"))
from run import evaluator_modules, tracker_modules, write_rows  # noqa: E402


MULTIPLIERS = {"half": 0.5, "baseline": 1.0, "double": 2.0}
METRICS = ("MOTA", "IDF1", "HOTA", "IDSW", "FP", "FN")


def replay(input_dir, work, split, settings, hashes, tracker_class, base_class):
    checks = {}
    buffers = {}
    for scene, info in split.items():
        cache = input_dir / "cache" / f"{scene}.npz"
        assert hashlib.sha256(cache.read_bytes()).hexdigest() == hashes[scene]["cache_sha256"]
        with np.load(cache, allow_pickle=False) as cached:
            boxes, offsets = cached["boxes"], cached["offsets"]
        assert len(offsets) == info["validation_frames"] + 1 and offsets[-1] == len(boxes)
        for variant, factor in MULTIPLIERS.items():
            config = settings[scene].copy()
            config["track_buffer"] = int(config["track_buffer"] * factor)
            base_class._count = 0
            # Preserve the baseline wrapper's constructor default frame_rate=30.
            tracker = tracker_class(SimpleNamespace(**config))
            tracker.stage2_score_floor = 0.10
            tracker.stage2_log = None
            buffers[(variant, scene)] = tracker.max_time_lost
            prediction = work / variant / "data" / f"{scene}.txt"
            prediction.parent.mkdir(parents=True, exist_ok=True)
            with prediction.open("w", newline="") as stream:
                writer = csv.writer(stream)
                for frame in range(1, len(offsets)):
                    dets = torch.from_numpy(boxes[offsets[frame - 1]:offsets[frame]].copy())
                    tracks = tracker.update(dets, [info["height"], info["width"]], [800, 1440])
                    for track in tracks:
                        x, y, w, h = track.tlwh
                        if w * h > 100 and h > 0 and w / h <= 1.6:
                            writer.writerow([frame, track.track_id, f"{x:.2f}", f"{y:.2f}",
                                             f"{w:.2f}", f"{h:.2f}", f"{track.score:.2f}", -1, -1, -1])
            assert tracker.frame_id == info["validation_frames"]
            if variant == "baseline":
                reference = input_dir / "trackers/full_bytetrack/data" / f"{scene}.txt"
                checks[scene] = prediction.read_bytes() == reference.read_bytes()
                assert checks[scene], f"Baseline prediction file changed: {scene}"
        print(scene, "baseline matched", flush=True)
    return checks, buffers


def metric_row(variant, scene, buffers, results):
    clear = results["CLEAR"][scene]
    hota = results["HOTA"][scene]
    identity = results["Identity"][scene]
    return dict(variant=variant, sequence=scene, effective_buffer_frames=buffers.get((variant, scene)),
                MOTA=float(clear["MOTA"])*100, IDF1=float(identity["IDF1"])*100,
                HOTA=float(np.mean(hota["HOTA"]))*100, AssA=float(np.mean(hota["AssA"]))*100,
                IDSW=int(clear["IDSW"]), Frag=int(clear["Frag"]),
                FP=int(clear["CLR_FP"]), FN=int(clear["CLR_FN"]))


def reappearance_rows(matches, split):
    gaps = [(1, 5), (6, 15), (16, 30), (31, None)]
    rows = []
    for scene, info in split.items():
        base = matches[("baseline", scene)]
        events = defaultdict(list)
        for (frame, gt), track in base.items():
            events[gt].append((frame, track))
        for gt, observations in events.items():
            for (first, _), (last, _) in zip(observations, observations[1:]):
                gap = last - first - 1
                if gap <= 0:
                    continue
                for variant in MULTIPLIERS:
                    outcome = matches[(variant, scene)]
                    a, b = outcome.get((first, gt)), outcome.get((last, gt))
                    classification = "unmatched_endpoint" if a is None or b is None else "same_id" if a == b else "different_id"
                    rows.append(dict(sequence=scene, variant=variant, gt_id=gt,
                                     start_original_frame=first + info["first_original_frame"] - 1,
                                     end_original_frame=last + info["first_original_frame"] - 1,
                                     baseline_gap_frames=gap, start_track_id=a, end_track_id=b,
                                     outcome=classification))
    summary = []
    for lo, hi in gaps:
        for variant in MULTIPLIERS:
            counts = Counter(r["outcome"] for r in rows if r["variant"] == variant and
                             r["baseline_gap_frames"] >= lo and (hi is None or r["baseline_gap_frames"] <= hi))
            summary.append(dict(baseline_gap_frames=f"{lo}+" if hi is None else f"{lo}-{hi}",
                                variant=variant, events=sum(counts.values()), same_id=counts["same_id"],
                                different_id=counts["different_id"], unmatched_endpoint=counts["unmatched_endpoint"]))
    return rows, summary


def evaluate(input_dir, work, split, buffers, dataset_class, metrics):
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(input_dir / "gt"), TRACKERS_FOLDER=str(work), TRACKERS_TO_EVAL=list(MULTIPLIERS),
               BENCHMARK="MOT17", SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True,
               SEQ_INFO={scene: info["validation_frames"] for scene, info in split.items()},
               DO_PREPROC=True, PRINT_CONFIG=False)
    dataset = dataset_class(cfg)
    matches, rows = {}, []
    for variant in MULTIPLIERS:
        results = {metric.get_name(): {} for metric in metrics}
        for scene in split:
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, scene), "pedestrian")
            observed = {}
            metrics[0].observe_match = lambda frame, track, gt, iou, switch: observed.update({(frame, gt): track})
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            matches[(variant, scene)] = observed
            rows.append(metric_row(variant, scene, buffers, results))
        for metric in metrics:
            per_scene = results[metric.get_name()]
            per_scene["COMBINED_SEQ"] = metric.combine_sequences(per_scene)
        rows.append(metric_row(variant, "COMBINED_SEQ", buffers, results))
    with (input_dir / "comparison.csv").open(newline="") as f:
        refs = {r["sequence"]: r for r in csv.DictReader(f) if r["variant"] == "full_bytetrack"}
    for row in rows:
        if row["variant"] == "baseline":
            ref = refs[row["sequence"]]
            assert all(abs(float(ref[key]) - row[key]) < 1e-6 for key in METRICS), row
    return rows, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "bytetrack", "trackeval", "work", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split = json.loads((args.input / "split_info.json").read_text())
    env = json.loads((args.input / "environment.json").read_text())
    hashes = json.loads((args.input / "cache_info.json").read_text())
    tracker, base = tracker_modules(args.bytetrack)
    dataset, metrics = evaluator_modules(args.trackeval)
    checks, buffers = replay(args.input, args.work, split, env["shared_settings"], hashes, tracker, base)
    rows, matches = evaluate(args.input, args.work, split, buffers, dataset, metrics)
    gap_details, gap_summary = reappearance_rows(matches, split)
    write_rows(args.output / "metrics.csv", rows)
    write_rows(args.output / "gap_summary.csv", gap_summary)
    write_rows(args.output / "gap_events.csv", gap_details)
    (args.output / "checks.json").write_text(json.dumps(
        {"frames": sum(i["validation_frames"] for i in split.values()),
         "baseline_prediction_files_byte_identical": checks,
         "baseline_metric_rows_matched": len(split) + 1,
         "baseline_metric_columns_checked": list(METRICS)}, indent=2) + "\n")
    for row in rows:
        if row["sequence"] == "COMBINED_SEQ":
            print(row)


if __name__ == "__main__":
    main()

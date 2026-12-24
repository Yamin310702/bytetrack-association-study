"""Frozen four-method local evaluation on MOT20 training sequences."""
import argparse
import configparser
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
import all_scenes as study
import tracker as original
sys.path.insert(0, str(PROJECT / "context_noise_study"))
from context_tracker import create_tracker, EVENTS

VARIANTS = ("adaptive", "recover_gap1", "score_scaled_R", "context_scaled_R")
SCENES = ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05")


def fingerprint(model):
    # Include imported helper code and the pinned evaluator, not only tracker.py.
    paths = list(PROJECT.rglob("*.py"))
    paths += list((PROJECT.parent / "stage2_score_experiment").glob("*.py"))
    return {str(p.relative_to(PROJECT.parent)): study.sha256(p)
            for p in sorted(paths) if p.is_file()} | {"model": study.sha256(model)}


def freeze(args):
    record = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  dataset="MOT20/train", scenes=args.scenes, variants=VARIANTS,
                  primary_metrics=["IDF1", "HOTA"],
                  secondary_metrics=["FP", "FN", "IDSW", "Frag", "low_visibility_recall_pct"],
                  rule="Recovery R: base if rival predicted IoU>=0.30, otherwise R*(0.60/score).",
                  buffer="one second, rounded to source FPS", parameter_search=False,
                  scope="External to MOT17 development scenes; no guarantee about detector pretraining overlap.",
                  interpretation="Report all four methods and all metrics, including regressions. No retuning after viewing results.",
                  sources=fingerprint(args.model))
    path = args.output / "frozen_plan.json"
    if path.exists():
        verify(args)
        print("Existing frozen plan verified; not replaced.")
    else:
        study.save_json(path, record)
        print("Frozen plan saved:", path)


def verify(args):
    path = args.output / "frozen_plan.json"
    if not path.exists():
        raise ValueError("Run --step freeze before loading the external data.")
    record = json.loads(path.read_text())
    if record["sources"] != fingerprint(args.model) or record["scenes"] != args.scenes:
        raise ValueError("Code, model or sequence selection changed since freeze. Keep this run unchanged; use a separate output and disclose any new protocol.")


def inventory(args):
    infos = []
    for name in args.scenes:
        directory = args.data_root / name
        cfg = configparser.ConfigParser()
        if not cfg.read(directory / "seqinfo.ini"):
            raise FileNotFoundError(f"Dataset not ready: {directory / 'seqinfo.ini'}. Download/extract MOT20 first.")
        s = cfg["Sequence"]
        frames = int(s["seqLength"])
        gt = directory / "gt/gt.txt"
        if not gt.is_file():
            raise FileNotFoundError(f"Public training ground truth required: {gt}")
        image_dir = directory / s["imDir"]
        images = [image_dir / f'{f:06}{s["imExt"]}' for f in range(1, frames + 1)]
        for image in images:
            if not image.is_file():
                raise FileNotFoundError(image)
        listing = "\n".join(f"{p.name},{p.stat().st_size},{p.stat().st_mtime_ns}" for p in images)
        import hashlib
        infos.append(dict(name=name, frames=frames, fps=int(s["frameRate"]),
                          width=int(s["imWidth"]), height=int(s["imHeight"]),
                          image_dir=str(image_dir), extension=s["imExt"], gt=str(gt),
                          gt_sha256=study.sha256(gt),
                          inventory_sha256=hashlib.sha256(listing.encode()).hexdigest()))
    path = args.output / "input_inventory.json"
    if path.exists() and json.loads(path.read_text()) != infos:
        raise ValueError("Dataset inventory changed during this experiment.")
    study.save_json(path, infos)
    return infos


def track(args, infos, model_hash):
    for info in infos:
        boxes, offsets = study.read_cache(args.output, info, study.cache_signature(info, model_hash))
        for variant in VARIANTS:
            policy = dict(recover_gap1="base", score_scaled_R="score", context_scaled_R="context").get(variant)
            tracker = (original.Tracker("adaptive", buffer=info["fps"]) if policy is None
                       else create_tracker(policy, info["fps"]))
            rows = []
            EVENTS.clear()
            for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
                obs = tracker.update([original.Detection(d[:4], float(d[4])) for d in boxes[start:end]])
                assert len({o.track_id for o in obs}) == len(obs)
                assert len({id(o.detection) for o in obs}) == len(obs)
                for o in obs:
                    x, y, right, bottom = o.detection.xyxy
                    rows.append([frame, o.track_id, x, y, right-x, bottom-y, o.detection.score, -1, -1, -1])
            target = args.output / "trackers" / variant / "data" / (info["name"] + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows)
            study.save_json(target.with_suffix(".json"), dict(
                prediction_sha256=study.sha256(target),
                cache_sha256=study.sha256(study.cache_paths(args.output, info["name"])[0])))
        print(info["name"], "four tracking variants completed", flush=True)


def evaluate(args, infos, model_hash):
    dataset_class, metrics = study.evaluator_modules(study.EVALUATOR)
    for info in infos:
        study.read_cache(args.output, info, study.cache_signature(info, model_hash))
        gt = np.loadtxt(info["gt"], delimiter=",", ndmin=2)
        if gt.shape[1] < 9:
            raise ValueError("Expected MOT ground truth with visibility column.")
        target = args.output / "gt" / info["name"] / "gt/gt.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(info["gt"]).read_bytes())
        for variant in VARIANTS:
            pred = args.output / "trackers" / variant / "data" / (info["name"] + ".txt")
            record = json.loads(pred.with_suffix(".json").read_text())
            assert record == dict(prediction_sha256=study.sha256(pred),
                                  cache_sha256=study.sha256(study.cache_paths(args.output, info["name"])[0]))
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(args.output / "gt"), TRACKERS_FOLDER=str(args.output / "trackers"),
               TRACKERS_TO_EVAL=list(VARIANTS), BENCHMARK="MOT20", SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={i["name"]: i["frames"] for i in infos})
    dataset = dataset_class(cfg)
    rows = []
    for variant in VARIANTS:
        results = {m.get_name(): {} for m in metrics}
        counts = {}
        for info in infos:
            scene = info["name"]
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, scene), "pedestrian")
            gt = np.loadtxt(info["gt"], delimiter=",", ndmin=2)
            low = {(int(r[0]), int(r[1])) for r in gt
                   if r[6] != 0 and r[7] == 1 and r[8] < .30 and 1 <= r[0] <= info["frames"]}
            hits = set()
            metrics[0].observe_match = lambda f, t, g, i, s: hits.add((f, g)) if (f, g) in low else None
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            counts[scene] = (len(low), len(hits))
        for metric in metrics:
            per_scene = results[metric.get_name()]
            per_scene["COMBINED_SEQ"] = metric.combine_sequences(per_scene)
        counts["COMBINED_SEQ"] = tuple(map(sum, zip(*counts.values())))
        for scene, (total, hits) in counts.items():
            c, i, h = (results[n][scene] for n in ("CLEAR", "Identity", "HOTA"))
            rows.append(dict(sequence=scene, variant=variant, FP=int(c["CLR_FP"]), FN=int(c["CLR_FN"]),
                             IDSW=int(c["IDSW"]), Frag=int(c["Frag"]), IDF1=100*float(i["IDF1"]),
                             HOTA=100*float(np.mean(h["HOTA"])), low_visibility_gt=total,
                             low_visibility_matched=hits,
                             low_visibility_recall_pct=100*hits/total if total else None))
    study.write_rows(args.output / "metrics.csv", rows)
    combined = [r for r in rows if r["sequence"] == "COMBINED_SEQ"]
    study.write_rows(args.output / "combined_metrics.csv", combined)
    study.save_json(args.output / "completed.json", dict(frames=sum(i["frames"] for i in infos),
                    sequences=args.scenes, variants=VARIANTS, benchmark="MOT20", metric_rows=len(rows)))
    for row in combined:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True, choices=("freeze", "check", "detect", "track", "evaluate"))
    parser.add_argument("--data-root", type=Path, default=Path.home() / "Downloads/MOT20/train")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--model", type=Path, default=PROJECT / "models/object_detection_yolox_2022nov.onnx")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Sequence names must be unique.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.step == "freeze":
        freeze(args)
        return
    verify(args)
    infos = inventory(args)
    model_hash = study.sha256(args.model)
    if args.step == "check":
        assert study.synthetic_controls()
        print("Source and GT files found. Frozen code verified.")
        print("Sequences:", args.scenes, "| Frames:", sum(i["frames"] for i in infos))
        print("Python:", sys.executable, "| OpenCV:", cv2.__version__)
    elif args.step == "detect":
        study.detect(args, infos, model_hash)
    elif args.step == "track":
        track(args, infos, model_hash)
    else:
        evaluate(args, infos, model_hash)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error

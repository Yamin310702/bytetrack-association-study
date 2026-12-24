"""Run YOLOX-S detection, custom tracking and TrackEval on seven MOT17 scenes."""
import argparse
import configparser
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from demo import YoloXDetector
from tracker import Detection, Tracker

lifecycle_path = Path(__file__).resolve().parent / "lifecycle_study" / "run.py"
spec = importlib.util.spec_from_file_location("lifecycle_experiment", lifecycle_path)
lifecycle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lifecycle)
CONFIGS = lifecycle.CONFIGS
synthetic_controls = lifecycle.synthetic_controls
evaluator_modules = lifecycle.evaluator_modules
write_rows = lifecycle.write_rows

PROJECT = Path(__file__).resolve().parent
SCENE_NUMBERS = ("02", "04", "05", "09", "10", "11", "13")
EVALUATOR = PROJECT / "full_video_study" / "vendor"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def scene_info(root, number, limit):
    name = f"MOT17-{number}-FRCNN"
    directory = root / name
    config = configparser.ConfigParser()
    if not config.read(directory / "seqinfo.ini"):
        raise FileNotFoundError(f"Missing seqinfo.ini for {name}: {directory}")
    info = config["Sequence"]
    length = int(info["seqLength"])
    frames = min(length, limit) if limit else length
    image_dir = directory / info["imDir"]
    images = [image_dir / f'{i:06}{info["imExt"]}' for i in range(1, frames + 1)]
    missing = next((image for image in images if not image.is_file()), None)
    if missing:
        raise FileNotFoundError(f"Missing source image: {missing}")
    gt = directory / "gt" / "gt.txt"
    if not gt.is_file():
        raise FileNotFoundError(f"Missing ground truth: {gt}")
    inventory = "\n".join(
        f"{image.name},{image.stat().st_size},{image.stat().st_mtime_ns}" for image in images
    )
    return dict(name=name, frames=frames, full_frames=length,
                width=int(info["imWidth"]), height=int(info["imHeight"]),
                fps=int(info["frameRate"]), image_dir=str(image_dir),
                extension=info["imExt"], gt=str(gt),
                inventory_sha256=hashlib.sha256(inventory.encode()).hexdigest())


def cache_paths(work, scene):
    return work / "cache" / f"{scene}.npz", work / "cache" / f"{scene}.json"


def cache_signature(info, model_hash):
    return dict(scene=info["name"], frames=info["frames"], model_sha256=model_hash,
                width=info["width"], height=info["height"],
                inventory_sha256=info["inventory_sha256"],
                detector="OpenCV Zoo YOLOX-S", input_size=[640, 640], minimum_score=0.10,
                nms_iou=0.50, coordinate_space="original JPEG", opencv=cv2.__version__,
                adapter_sha256=sha256(PROJECT / "demo.py"))


def read_cache(work, info, signature):
    cache, record = cache_paths(work, info["name"])
    if not cache.is_file() or not record.is_file():
        raise FileNotFoundError(f"Run the detect step first for {info['name']}.")
    metadata = json.loads(record.read_text())
    if metadata["signature"] != signature or metadata["cache_sha256"] != sha256(cache):
        raise ValueError(f"Cache differs from the requested input/configuration: {cache}")
    with np.load(cache, allow_pickle=False) as data:
        boxes, offsets = data["boxes"], data["offsets"]
    if (boxes.ndim != 2 or boxes.shape[1] != 5 or offsets.dtype.kind not in "iu"
            or len(offsets) != info["frames"] + 1 or offsets[0] != 0
            or offsets[-1] != len(boxes) or np.any(np.diff(offsets) < 0)
            or not np.isfinite(boxes).all() or np.any(boxes[:, 2:4] <= boxes[:, :2])
            or np.any((boxes[:, 4] < .10) | (boxes[:, 4] > 1))):
        raise ValueError(f"Invalid detection cache: {cache}")
    return boxes, offsets


def detect(args, infos, model_hash):
    detector = None
    (args.output / "cache").mkdir(parents=True, exist_ok=True)
    for info in infos:
        signature = cache_signature(info, model_hash)
        target, record = cache_paths(args.output, info["name"])
        if target.is_file() and record.is_file():
            read_cache(args.output, info, signature)
            print(info["name"], "validated cache reused", flush=True)
            continue
        if detector is None:
            detector = YoloXDetector(args.model)
        rows, offsets = [], [0]
        for frame in range(1, info["frames"] + 1):
            image = Path(info["image_dir"]) / f'{frame:06}{info["extension"]}'
            pixels = cv2.imread(str(image))
            if pixels is None or pixels.shape[:2] != (info["height"], info["width"]):
                raise ValueError(f"Cannot read the expected image dimensions: {image}")
            rows.extend([*d.xyxy, d.score] for d in detector.detect(pixels))
            offsets.append(len(rows))
            if frame % 100 == 0 or frame == info["frames"]:
                print(f'{info["name"]}: detection {frame}/{info["frames"]}', flush=True)
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, boxes=np.asarray(rows, dtype=float).reshape(-1, 5),
                                offsets=np.asarray(offsets, dtype=np.int64))
        temporary.replace(target)
        save_json(record, dict(signature=signature, cache_sha256=sha256(target)))
        read_cache(args.output, info, signature)


def track(args, infos, model_hash):
    assert synthetic_controls()
    stages = []
    for info in infos:
        boxes, offsets = read_cache(args.output, info, cache_signature(info, model_hash))
        for variant, config in CONFIGS.items():
            # A one-second buffer makes the time duration consistent across source FPS.
            tracker = Tracker(**config, buffer=info["fps"])
            rows, stage_counts = [], {}
            for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
                observations = tracker.update([Detection(d[:4], float(d[4])) for d in boxes[start:end]])
                assert len({o.track_id for o in observations}) == len(observations)
                assert len({id(o.detection) for o in observations}) == len(observations)
                for o in observations:
                    x, y, right, bottom = o.detection.xyxy
                    rows.append([frame, o.track_id, x, y, right-x, bottom-y, o.detection.score, -1, -1, -1])
                    stage_counts[o.stage] = stage_counts.get(o.stage, 0) + 1
            target = args.output / "trackers" / variant / "data" / f'{info["name"]}.txt'
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".txt.tmp")
            with temporary.open("w", newline="") as stream:
                import csv
                csv.writer(stream).writerows(rows)
            temporary.replace(target)
            save_json(target.with_suffix(".json"), dict(
                tracker_sha256=sha256(PROJECT / "tracker.py"), config=config, frames=info["frames"],
                buffer=info["fps"], cache_sha256=sha256(cache_paths(args.output, info["name"])[0]),
                prediction_sha256=sha256(target)))
            stages.append(dict(scene=info["name"], variant=variant, frames=info["frames"],
                               buffer_frames=info["fps"], boxes=len(rows), **{
                                   key: stage_counts.get(key, 0)
                                   for key in ("high", "low", "confirmation", "recovery")}))
        print(info["name"], "all six tracking variants completed", flush=True)
    write_rows(args.output / "stages.csv", stages)


def evaluate(args, infos, model_hash):
    for info in infos:
        read_cache(args.output, info, cache_signature(info, model_hash))
        gt = np.loadtxt(info["gt"], delimiter=",", ndmin=2)
        gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= info["frames"])]
        target = args.output / "gt" / info["name"] / "gt" / "gt.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(target, gt, delimiter=",", fmt="%.10g")
        for name, config in CONFIGS.items():
            prediction = args.output / "trackers" / name / "data" / f'{info["name"]}.txt'
            record = json.loads(prediction.with_suffix(".json").read_text())
            assert record == dict(
                tracker_sha256=sha256(PROJECT / "tracker.py"), config=config, frames=info["frames"],
                buffer=info["fps"], cache_sha256=sha256(cache_paths(args.output, info["name"])[0]),
                prediction_sha256=sha256(prediction)), f"Rerun track step: {prediction}"
    dataset_class, metrics = evaluator_modules(EVALUATOR)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(args.output / "gt"), TRACKERS_FOLDER=str(args.output / "trackers"),
               TRACKERS_TO_EVAL=list(CONFIGS), BENCHMARK="MOT17", SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True, DO_PREPROC=True,
               SEQ_INFO={i["name"]: i["frames"] for i in infos}, PRINT_CONFIG=False)
    dataset = dataset_class(cfg)
    rows = []
    for variant in CONFIGS:
        results = {m.get_name(): {} for m in metrics}
        low_counts = {}
        for info in infos:
            scene = info["name"]
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, scene), "pedestrian")
            gt = np.loadtxt(args.output / "gt" / scene / "gt/gt.txt", delimiter=",", ndmin=2)
            low = {(int(r[0]), int(r[1])) for r in gt if r[6] != 0 and r[7] == 1 and r[8] < .30}
            hits = set()
            def observe(frame, track_id, person, iou, switched):
                if (frame, person) in low:
                    hits.add((frame, person))
            metrics[0].observe_match = observe
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            low_counts[scene] = (len(low), len(hits))
        for metric in metrics:
            values = results[metric.get_name()]
            values["COMBINED_SEQ"] = metric.combine_sequences(values)
        low_counts["COMBINED_SEQ"] = tuple(map(sum, zip(*low_counts.values())))
        for scene, (low_total, low_hits) in low_counts.items():
            clear, identity, hota = (results[k][scene] for k in ("CLEAR", "Identity", "HOTA"))
            rows.append(dict(sequence=scene, variant=variant, FP=int(clear["CLR_FP"]),
                             FN=int(clear["CLR_FN"]), IDSW=int(clear["IDSW"]),
                             IDF1=100*float(identity["IDF1"]),
                             HOTA=100*float(np.mean(hota["HOTA"])), Frag=int(clear["Frag"]),
                             low_visibility_gt=low_total, low_visibility_matched=low_hits,
                             low_visibility_recall_pct=100*low_hits/low_total if low_total else None))
    write_rows(args.output / "metrics.csv", rows)
    combined = [r for r in rows if r["sequence"] == "COMBINED_SEQ"]
    write_rows(args.output / "combined_metrics.csv", combined)
    for row in combined:
        print(row)
    save_json(args.output / "completed.json", dict(
        scenes=[i["name"] for i in infos], frames=sum(i["frames"] for i in infos),
        variants=len(CONFIGS), metric_rows=len(rows), smoke=args.max_frames is not None,
        detector="YOLOX-S", source="MOT17 original JPEGs",
        scope="Development evaluation; scenes were used for earlier analysis."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["check", "detect", "track", "evaluate"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/Users/yaminmyataung/Downloads/MOT17/train"))
    parser.add_argument("--model", type=Path, default=PROJECT / "models/object_detection_yolox_2022nov.onnx")
    parser.add_argument("--output", type=Path, default=PROJECT / "all_scenes_results")
    parser.add_argument("--scenes", choices=SCENE_NUMBERS, nargs="+", default=list(SCENE_NUMBERS))
    parser.add_argument("--max-frames", type=int, help="Software smoke check only; use a separate output folder.")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Each scene number must occur only once.")
    if not args.model.is_file():
        raise FileNotFoundError(f"YOLOX model missing: {args.model}")
    if not (EVALUATOR / "trackeval/metrics/clear.py").is_file():
        raise FileNotFoundError(f"Pinned TrackEval source missing: {EVALUATOR}")
    args.output.mkdir(parents=True, exist_ok=True)
    infos = [scene_info(args.data_root, number, args.max_frames) for number in args.scenes]
    model_hash = sha256(args.model)
    if args.step == "check":
        for info in infos:
            print(info["name"], info["frames"], "frames,", info["fps"], "FPS: source files found")
        print("Total:", sum(i["frames"] for i in infos), "frames.")
        print("Python:", sys.executable, "| OpenCV:", cv2.__version__)
        assert synthetic_controls()
        print("Tracker lifecycle controls passed. Ready for detect.")
    elif args.step == "detect":
        detect(args, infos, model_hash)
    elif args.step == "track":
        track(args, infos, model_hash)
    else:
        evaluate(args, infos, model_hash)


if __name__ == "__main__":
    main()

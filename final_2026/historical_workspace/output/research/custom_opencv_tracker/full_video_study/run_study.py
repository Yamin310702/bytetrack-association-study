"""Detect once on all 600 source-video frames, compare three custom tracker modes."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
from demo import YoloXDetector, draw
from tracker import Detection, Tracker

sys.path.insert(0, str(PROJECT.parents[0] / "stage2_score_experiment"))
from run import evaluator_modules

VIDEO = Path("/Users/yaminmyataung/Downloads/MOT17-02-DPM-raw.mp4")
GT = Path("/Users/yaminmyataung/Downloads/MOT17/train/MOT17-02-FRCNN/gt/gt.txt")
MODEL = PROJECT / "models/object_detection_yolox_2022nov.onnx"
SCENE = "MOT17-02-FRCNN"
MODES = ("fixed-010", "fixed-015", "adaptive")


def cached_detections():
    target = HERE / "detections.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            return saved["boxes"], saved["offsets"]
    detector = YoloXDetector(MODEL)
    capture = cv2.VideoCapture(str(VIDEO))
    boxes, offsets = [], [0]
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = detector.detect(frame)
            boxes.extend([*d.xyxy, d.score] for d in detections)
            offsets.append(len(boxes))
            count += 1
            if count % 100 == 0:
                print(f"YOLOX detection {count}/600", flush=True)
    finally:
        capture.release()
    assert count == 600
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 5)
    offsets = np.asarray(offsets, dtype=np.int64)
    np.savez_compressed(target, boxes=boxes, offsets=offsets)
    return boxes, offsets


def replay(boxes, offsets):
    trackers = [Tracker(mode, buffer=30) for mode in MODES]
    rows = {mode: [] for mode in MODES}
    cap = cv2.VideoCapture(str(VIDEO))
    writers = {}
    try:
        for mode in MODES:
            writer = cv2.VideoWriter(str(HERE/f"{mode}.mp4"), cv2.CAP_FFMPEG,
                                     cv2.VideoWriter_fourcc(*"avc1"), 30, (960, 540))
            assert writer.isOpened()
            writers[mode] = writer
        for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == (540, 960)
            detections = [Detection(d[:4], float(d[4])) for d in boxes[start:end]]
            for mode, tracker in zip(MODES, trackers, strict=True):
                observations = tracker.update(detections)
                assert len({o.track_id for o in observations}) == len(observations)
                for o in observations:
                    # Input video is half the annotated resolution.
                    x,y,right,bottom = o.detection.xyxy * 2
                    rows[mode].append([index,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
                display = frame.copy()
                draw(display, observations, index, mode)
                writers[mode].write(display)
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()
    assert len(offsets)-1 == 600
    for mode, predictions in rows.items():
        path = HERE/"trackers"/mode/"data"/f"{SCENE}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(predictions)


def evaluate():
    gt_path = HERE/"gt"/SCENE/"gt/gt.txt"
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_bytes(GT.read_bytes())
    dataset_class, metrics = evaluator_modules(HERE/"vendor")
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(HERE/"gt"), TRACKERS_FOLDER=str(HERE/"trackers"),
               TRACKERS_TO_EVAL=list(MODES),BENCHMARK="MOT17",SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True, DO_PREPROC=True,SEQ_INFO={SCENE:600},PRINT_CONFIG=False)
    dataset = dataset_class(cfg)
    out = []
    annotations = np.loadtxt(GT, delimiter=",")
    low = {(int(v[0]),int(v[1])) for v in annotations if v[6] and v[7]==1 and v[8]<.3}
    for mode in MODES:
        data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(mode,SCENE),"pedestrian")
        hits = set()
        def observe(frame, track, gt, iou, switch):
            if (frame,gt) in low:
                hits.add((frame,gt))
        metrics[0].observe_match = observe
        result = {m.get_name():m.eval_sequence(data) for m in metrics}
        clear, identity, hota = (result[k] for k in ("CLEAR","Identity","HOTA"))
        out.append(dict(mode=mode,frames=600,FP=int(clear["CLR_FP"]),FN=int(clear["CLR_FN"]),
                        IDSW=int(clear["IDSW"]),IDF1=100*float(identity["IDF1"]),
                        HOTA=100*float(np.mean(hota["HOTA"])),low_visibility_gt=len(low),
                        low_visibility_matched=len(hits),low_visibility_recall_pct=100*len(hits)/len(low)))
    with (HERE/"metrics.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for row in out:
        print(row,flush=True)


if __name__ == "__main__":
    boxes, offsets = cached_detections()
    replay(boxes,offsets)
    evaluate()
    record=dict(sequence=SCENE,frame_start=1,frame_end=600,video_resolution=[960,540],
                annotation_resolution=[1920,1080],coordinate_multiplier=2,buffer=30,
                detector="OpenCV Zoo YOLOX-S",detector_input=[640,640],
                model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                detections_sha256=hashlib.sha256((HERE/"detections.npz").read_bytes()).hexdigest(),
                trackeval_revision="12c8791b303e0a0b50f753af204249e622d0281a",
                scope="Development evaluation on MOT17-02. All modes share one detection cache.",
                numpy=np.__version__,opencv=cv2.__version__)
    (HERE/"execution.json").write_text(json.dumps(record,indent=2)+"\n")

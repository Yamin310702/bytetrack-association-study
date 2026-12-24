"""Compare our tracker policies using fixed YOLOX-X detections and TrackEval."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from tracker import Detection, Tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2_score_experiment"))
from run import evaluator_modules, write_rows  # Uses TrackEval loaders only.


MODES = ["high-only", "fixed-010", "fixed-015", "adaptive"]


def replay(root, predictions, split):
    hashes = json.loads((root / "cache_info.json").read_text())
    settings = json.loads((root / "environment.json").read_text())["shared_settings"]
    for scene, info in split.items():
        cache = root / "cache" / f"{scene}.npz"
        if hashlib.sha256(cache.read_bytes()).hexdigest() != hashes[scene]["cache_sha256"]:
            raise ValueError(f"Detection cache hash differs for {scene}")
        with np.load(cache, allow_pickle=False) as saved:
            boxes, offsets = saved["boxes"], saved["offsets"]
        assert len(offsets) == info["validation_frames"] + 1 and offsets[-1] == len(boxes)
        xys = boxes[:, :4].astype(float) / min(800/info["height"], 1440/info["width"])
        scores = boxes[:, 4]*boxes[:, 5]
        trackers = [Tracker(mode, buffer=settings[scene]["track_buffer"]) for mode in MODES]
        frame_outputs = [[] for _ in MODES]
        for frame, (start,end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
            detections = [
                Detection(box, float(score))
                for box, score, label in zip(xys[start:end], scores[start:end], boxes[start:end, 6], strict=True)
                if label == 0 and score >= .10 and np.all(box[2:] > box[:2])
            ]
            for tracker, rows in zip(trackers, frame_outputs, strict=True):
                observations = tracker.update(detections)
                assert len({o.track_id for o in observations}) == len(observations)
                for o in observations:
                    x,y,right,bottom = o.detection.xyxy
                    w,h = right-x,bottom-y
                    if w*h > 100 and w/h <= 1.6:
                        rows.append([frame,o.track_id,f"{x:.4f}",f"{y:.4f}",f"{w:.4f}",f"{h:.4f}",
                                     f"{o.detection.score:.6f}",-1,-1,-1])
        for mode, rows in zip(MODES, frame_outputs, strict=True):
            path = predictions/mode/"data"/f"{scene}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
        print(scene,info["validation_frames"],"frames",flush=True)


def evaluate(root, predictions, split, trackeval):
    dataset_class, metrics = evaluator_modules(trackeval)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(root/"gt"),TRACKERS_FOLDER=str(predictions),TRACKERS_TO_EVAL=MODES,
               BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,DO_PREPROC=True,
               SEQ_INFO={k:v["validation_frames"] for k,v in split.items()},PRINT_CONFIG=False)
    dataset = dataset_class(cfg)
    rows = []
    for mode in MODES:
        results = {metric.get_name():{} for metric in metrics}
        coverage = {}
        for scene in split:
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(mode,scene),"pedestrian")
            gt = np.loadtxt(root/"gt"/scene/"gt/gt.txt",delimiter=",")
            low = {(int(v[0]),int(v[1])) for v in gt if v[6] and v[7]==1 and v[8]<.30}
            matched = set()
            def observe(frame, track, gt_id, iou, switch):
                if (frame,gt_id) in low:
                    matched.add((frame,gt_id))
            metrics[0].observe_match = observe
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            coverage[scene] = (len(low),len(matched))
        key = "COMBINED_SEQ"
        for metric in metrics:
            per_scene = results[metric.get_name()]
            per_scene[key] = metric.combine_sequences(per_scene)
        coverage[key] = tuple(map(sum,zip(*coverage.values())))
        for scene in (*split,key):
            clear,hota,identity = (results[name][scene] for name in ("CLEAR","HOTA","Identity"))
            total,hits = coverage[scene]
            rows.append(dict(mode=mode, sequence=scene, IDF1=float(identity["IDF1"])*100,
                             HOTA=float(np.mean(hota["HOTA"]))*100, IDSW=int(clear["IDSW"]),
                             FP=int(clear["CLR_FP"]),FN=int(clear["CLR_FN"]), low_visibility_gt=total,
                             low_visibility_matched=hits,low_visibility_recall_pct=100*hits/total if total else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input","trackeval","predictions","output"):
        parser.add_argument(f"--{name}",required=True,type=Path)
    args = parser.parse_args()
    split = json.loads((args.input/"split_info.json").read_text())
    replay(args.input,args.predictions,split)
    rows = evaluate(args.input,args.predictions,split,args.trackeval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output,rows)
    for row in rows:
        if row["sequence"]=="COMBINED_SEQ":
            print(row)


if __name__=="__main__":
    main()

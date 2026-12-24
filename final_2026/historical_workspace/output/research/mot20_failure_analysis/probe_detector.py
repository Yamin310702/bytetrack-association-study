"""Inspect twelve fixed frames before score filtering and NMS, without retuning."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location("mot20_failure_tools", Path(__file__).with_name("run.py"))
analysis = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = analysis
spec.loader.exec_module(analysis)
HERE, PROJECT, ROOT, ious, write = (getattr(analysis, k) for k in ("HERE", "PROJECT", "ROOT", "ious", "write"))
sys.path.insert(0, str(PROJECT))
from demo import YoloXDetector


def main():
    detector = YoloXDetector(PROJECT / "models/object_detection_yolox_2022nov.onnx")
    infos = json.loads((ROOT / "input_inventory.json").read_text())
    rows, people = [], []
    for info in infos:
        gt = np.loadtxt(info["gt"], delimiter=",", ndmin=2)
        with np.load(ROOT / "cache" / (info["name"] + ".npz")) as cache:
            cached, offsets = cache["boxes"], cache["offsets"]
        # Chosen without searching for best or worst detector output.
        frames = [max(1, round(info["frames"]*f)) for f in (.1, .5, .9)]
        for frame in frames:
            image = cv2.imread(str(Path(info["image_dir"]) / f'{frame:06}{info["extension"]}'))
            height, width = image.shape[:2]
            scale = min(640/width, 640/height)
            resized = cv2.resize(image, (int(width*scale), int(height*scale)))
            padded = np.full((640, 640, 3), 114, np.uint8)
            padded[:resized.shape[0], :resized.shape[1]] = resized
            detector.net.setInput(cv2.dnn.blobFromImage(padded, swapRB=True))
            raw = detector.net.forward()[0]
            classes = raw[:, 5:].argmax(axis=1)
            score = raw[:, 4]*raw[:, 5]
            center = (raw[:, :2]+detector.grid)*detector.strides
            size = np.exp(raw[:, 2:4])*detector.strides
            allboxes = np.c_[center-size/2, center+size/2]/scale
            valid = (classes == 0) & (score >= .1)
            before = allboxes[valid]
            conf = score[valid]
            xywh = np.c_[before[:, :2], before[:, 2:]-before[:, :2]]
            keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), .099999, .5)).reshape(-1)
            reproduced = np.c_[before[keep], conf[keep]]
            post = cached[offsets[frame-1]:offsets[frame]]
            assert reproduced.shape == post.shape and np.allclose(reproduced, post, rtol=1e-6, atol=1e-5), (info["name"], frame)
            eligible = gt[(gt[:, 0] == frame) & (gt[:, 6] != 0) & (gt[:, 7] == 1)]
            sim = ious(eligible[:, 2:6], allboxes)
            candidates = sim >= .5
            best_person = np.max(np.where(candidates & (classes[None] == 0), score[None], -1), axis=1)
            best_any = np.max(np.where(candidates, score[None], -1), axis=1)
            postsim = ious(eligible[:, 2:6], post[:, :4])
            postbest = postsim.max(axis=1) if len(post) else np.zeros(len(eligible))
            count = dict(post_candidate=0, removed_by_nms=0,
                         person_score_below010=0, class_argmax_filter=0,
                         no_person_argmax_box_iou050=0)
            for j in range(len(eligible)):
                if postbest[j] >= .5:
                    label = "post_candidate"
                elif best_person[j] >= .1:
                    label = "removed_by_nms"
                elif best_any[j] >= .1:
                    label = "class_argmax_filter"
                elif best_person[j] >= 0:
                    label = "person_score_below010"
                else:
                    label = "no_person_argmax_box_iou050"
                count[label] += 1
                people.append(dict(sequence=info["name"], frame=frame, gt_id=int(eligible[j, 1]),
                                   reason=label, best_person_candidate_score=float(best_person[j]),
                                   network_height_px=float(eligible[j, 5]*scale),
                                   visibility=float(eligible[j, 8])))
            rows.append(dict(sequence=info["name"], frame=frame, gt=len(eligible),
                             **count, cache_reproduction=True))
            print(info["name"], frame, count, flush=True)
    write(HERE / "sampled_detector_stages.csv", rows)
    write(HERE / "sampled_people.csv", people)
    (HERE / "sample_probe_notes.txt").write_text(
        "12 fixed frames: 10%, 50%, 90% of each of four sequences. No parameter changes.\n"
        "Exact original adapter reproduction checked against cached detections.\n"
        "Categories use existence of a candidate at IoU>=0.50, not one-to-one recall.\n"
        "GT is marked pedestrian; detector distractor preprocessing is not applied to this stage attribution.\n"
        "Very low raw scores are not reliable detections. Their boxes may overlap GT by chance.\n"
        "NMS removals and score filtering counts are descriptive stage losses, not proven net benefits of changing thresholds.\n"
        "This small sample cannot establish whole-dataset stage proportions.\n")


if __name__ == "__main__":
    main()

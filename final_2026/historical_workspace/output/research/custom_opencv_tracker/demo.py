"""Run YOLOX-S with OpenCV DNN and overlay IDs from the custom tracker."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from tracker import Detection, Tracker


class YoloXDetector:
    """Decode the 640×640 YOLOX-S ONNX model from OpenCV Zoo."""

    def __init__(self, model):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        coordinates, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.indices((640 // stride, 640 // stride))
            coordinates.append(np.stack((x.ravel(), y.ravel()), axis=1))
            strides.append(np.full((x.size, 1), stride))
        self.grid = np.concatenate(coordinates)
        self.strides = np.concatenate(strides)

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(640 / width, 640 / height)
        image = cv2.resize(frame, (int(width * scale), int(height * scale)))
        padded = np.full((640, 640, 3), 114, np.uint8)
        padded[:image.shape[0], :image.shape[1]] = image
        self.net.setInput(cv2.dnn.blobFromImage(padded, swapRB=True))
        raw = self.net.forward()
        if raw.shape != (1, len(self.grid), 85):
            raise ValueError(f"Expected OpenCV Zoo YOLOX-S output, got {raw.shape}")
        raw = raw[0]
        classes = raw[:, 5:].argmax(axis=1)
        confidence = raw[:, 4] * raw[:, 5]  # COCO class 0: person.
        eligible = (classes == 0) & (confidence >= .10)
        if not eligible.any():
            return []
        scores = confidence[eligible]
        center = (raw[eligible, :2] + self.grid[eligible]) * self.strides[eligible]
        size = np.exp(raw[eligible, 2:4]) * self.strides[eligible]
        xyxy = np.c_[center - size / 2, center + size / 2] / scale
        xywh = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]
        keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), .099999, .50)).reshape(-1)
        return [Detection(xyxy[i], float(scores[i])) for i in keep]


def draw(frame, observations, index, mode):
    dark = (29, 45, 41)
    cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 780), 62), dark, cv2.FILLED)
    cv2.putText(frame, f"YOLOX-S + custom Kalman tracker | {mode} | frame {index}",
                (15, 39), cv2.FONT_HERSHEY_SIMPLEX, .70, (224, 255, 239), 2, cv2.LINE_AA)
    for observation in observations:
        box = np.rint(observation.detection.xyxy).astype(int)
        left, top, right, bottom = box
        color = (97, 225, 144) if observation.stage == "high" else (81, 191, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        label = f"T{observation.track_id}  {observation.detection.score:.2f}"
        cv2.putText(frame, label, (max(0, left), max(16, top - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .60, dark, 4, cv2.LINE_AA)
        cv2.putText(frame, label, (max(0, left), max(16, top - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .60, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["high-only", "fixed-010", "fixed-015", "adaptive"], default="fixed-010")
    parser.add_argument("--birth-threshold", type=float, default=0.60,
                        help="Minimum score for starting a tentative track.")
    parser.add_argument("--confirmation-floor", type=float, default=0.60,
                        help="Minimum score for a low-score confirmation experiment.")
    parser.add_argument("--low-recovery-gap", type=int, default=0,
                        help="Maximum missed frames before low-score recovery; zero disables it.")
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.start_frame < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Frame numbers and limits must be positive.")
    detector = YoloXDetector(args.model)
    tracker = Tracker(args.mode, birth_threshold=args.birth_threshold,
                      confirmation_floor=args.confirmation_floor,
                      low_recovery_gap=args.low_recovery_gap)
    cap = cv2.VideoCapture(str(args.input))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {args.input}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame - 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, frame = cap.read()
        if not ok or fps <= 0:
            raise ValueError("Could not read the requested starting frame or FPS.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"avc1"), fps, frame.shape[1::-1])
        if not writer.isOpened():
            writer.release()
            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        if not writer.isOpened():
            raise ValueError(f"Cannot write {args.output}")
        count = 0
        output_rows = 0
        with args.output.with_suffix(".csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["original_frame", "track_id", "x1", "y1", "x2", "y2", "score", "association_stage"])
            while ok:
                index = args.start_frame + count
                observations = tracker.update(detector.detect(frame))
                for o in observations:
                    rows.writerow([index, o.track_id, *o.detection.xyxy, o.detection.score, o.stage])
                    output_rows += 1
                draw(frame, observations, index, args.mode)
                writer.write(frame)
                count += 1
                if args.max_frames is not None and count >= args.max_frames:
                    break
                ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    print(f"Processed {count} frames and wrote {output_rows} tracked boxes: {args.output}")


if __name__ == "__main__":
    main()

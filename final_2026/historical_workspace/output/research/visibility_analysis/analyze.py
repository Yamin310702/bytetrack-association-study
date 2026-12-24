"""Compare frame-level pedestrian coverage by MOT17 ground-truth visibility."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


BINS = ("[0.00, 0.30)", "[0.30, 0.70)", "[0.70, 1.00]")
VARIANTS = ("high_only", "full_bytetrack")
IOU_THRESHOLD = 0.5


def group_by_frame(path, frame_count, *, ground_truth=False):
    columns = 9 if ground_truth else 6
    rows = np.loadtxt(path, delimiter=",", usecols=range(columns), ndmin=2)
    if ground_truth:
        rows = rows[(rows[:, 6] != 0) & (rows[:, 7] == 1)]
        if not np.all((0 <= rows[:, 8]) & (rows[:, 8] <= 1)):
            raise ValueError(f"Unexpected pedestrian visibility in {path}")
    if (
        not np.isfinite(rows).all()
        or not np.all(rows[:, 0] == rows[:, 0].astype(int))
        or not np.all((1 <= rows[:, 0]) & (rows[:, 0] <= frame_count))
        or not np.all(rows[:, 4:6] > 0)
        or len(np.unique(rows[:, :2], axis=0)) != len(rows)
    ):
        raise ValueError(f"Unexpected MOT rows in {path}")
    order = np.argsort(rows[:, 0], kind="stable")
    rows = rows[order]
    return np.split(rows, np.searchsorted(rows[:, 0], np.arange(2, frame_count + 1)))


def covered(gt_boxes, prediction_boxes):
    match = np.zeros(len(gt_boxes), dtype=bool)
    if not len(gt_boxes) or not len(prediction_boxes):
        return match
    gt = gt_boxes[:, None, :]
    pred = prediction_boxes[None, :, :]
    start = np.maximum(gt[..., :2], pred[..., :2])
    end = np.minimum(gt[..., :2] + gt[..., 2:], pred[..., :2] + pred[..., 2:])
    overlap = np.maximum(end - start, 0).prod(axis=-1)
    union = gt[..., 2:].prod(axis=-1) + pred[..., 2:].prod(axis=-1) - overlap
    iou = overlap / union
    valid = iou >= IOU_THRESHOLD
    # Prioritize the largest number of valid pairs, then their total IoU.
    reward = np.where(valid, min(iou.shape) + 1 + iou, 0)
    gt_idx, pred_idx = linear_sum_assignment(reward, maximize=True)
    match[gt_idx] = valid[gt_idx, pred_idx]
    return match


def analyze(root, split):
    counts = {}
    for scene, info in split.items():
        frames = info["validation_frames"]
        gt = group_by_frame(root / "gt" / scene / "gt" / "gt.txt", frames, ground_truth=True)
        trackers = [
            group_by_frame(root / "trackers" / variant / "data" / f"{scene}.txt", frames)
            for variant in VARIANTS
        ]
        counts[scene] = np.zeros((len(BINS), 5), dtype=int)
        for frame_gt, high, full in zip(gt, *trackers, strict=True):
            visibility = np.digitize(frame_gt[:, 8], (0.30, 0.70))
            high_hits = covered(frame_gt[:, 2:6], high[:, 2:6])
            full_hits = covered(frame_gt[:, 2:6], full[:, 2:6])
            masks = (
                np.ones(len(frame_gt), dtype=bool), high_hits, full_hits,
                full_hits & ~high_hits, high_hits & ~full_hits,
            )
            for col, mask in enumerate(masks):
                counts[scene][:, col] += np.bincount(visibility[mask], minlength=len(BINS))
    counts["ALL_SEQUENCES"] = np.sum(list(counts.values()), axis=0)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_root", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    split = json.loads((args.review_root / "split_info.json").read_text())
    counts = analyze(args.review_root, split)
    with args.output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "sequence", "visibility", "gt_boxes", "high_only_matched", "full_matched",
            "full_only_matches", "high_only_matches", "high_only_recall_pct",
            "full_recall_pct", "recall_difference_pp",
        ])
        for scene, table in counts.items():
            for group, (gt, high, full, added, lost) in zip(BINS, table, strict=True):
                assert full - high == added - lost
                rates = [f"{100 * value / gt:.6f}" if gt else "" for value in (high, full, full - high)]
                writer.writerow([scene, group, gt, high, full, added, lost, *rates])


if __name__ == "__main__":
    main()

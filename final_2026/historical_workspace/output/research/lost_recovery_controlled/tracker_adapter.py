"""An independent pedestrian tracker with OpenCV Kalman prediction and IoU matching."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    xyxy: np.ndarray
    score: float


@dataclass(frozen=True)
class Observation:
    track_id: int
    detection: Detection
    stage: str


def measurement(xyxy):
    left, top, right, bottom = xyxy
    return np.array([(left + right) / 2, (top + bottom) / 2, right - left, bottom - top])


class Track:
    def __init__(self, track_id, detection, frame):
        self.id = track_id
        self.last_seen = frame
        self.last_high = frame if detection.score >= 0.60 else 0
        self.confirmed = False
        self.filter = cv2.KalmanFilter(8, 4, 0, cv2.CV_64F)
        self.filter.transitionMatrix = np.block([[np.eye(4), np.eye(4)], [np.zeros((4, 4)), np.eye(4)]])
        self.filter.measurementMatrix = np.eye(4, 8)
        observed = measurement(detection.xyxy)
        self.filter.statePost = np.r_[observed, np.zeros(4)].reshape(8, 1)
        height = max(observed[3], 1.0)
        self.filter.errorCovPost = np.diag((height * np.array([.10]*4 + [.0625]*4))**2)

    def predict(self):
        height = max(float(self.filter.statePost[3, 0]), 1.0)
        self.filter.processNoiseCov = np.diag((height * np.array([.05]*4 + [.00625]*4))**2)
        self.filter.measurementNoiseCov = np.eye(4) * (height * .05)**2
        cx, cy, w, h = self.filter.predict()[:4, 0]
        w, h = max(w, 1), max(h, 1)
        return np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

    def update(self, detection, frame, *, high):
        self.filter.correct(measurement(detection.xyxy).reshape(4, 1))
        self.last_seen = frame
        if high:
            self.last_high = frame
            self.confirmed = True


def iou_matrix(track_boxes, detection_boxes):
    a, b = track_boxes[:, None, :], detection_boxes[None, :, :]
    overlap = np.maximum(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0)
    intersection = overlap.prod(axis=-1)
    union = (a[..., 2:] - a[..., :2]).prod(axis=-1) + (b[..., 2:] - b[..., :2]).prod(axis=-1) - intersection
    return intersection / union


def assign(tracks, detections, predictions, min_iou, min_scores):
    if not tracks or not detections:
        return []
    a = np.stack([predictions[t.id] for t in tracks])
    b = np.stack([d.xyxy for d in detections])
    overlaps = iou_matrix(a, b)
    scores = np.array([d.score for d in detections])
    allowed = (overlaps >= min_iou) & (scores >= np.asarray(min_scores)[:, None])
    # Maximize the number of eligible assignments first, then their summed IoU.
    reward = np.where(allowed, min(len(tracks), len(detections)) + 1 + overlaps, 0.0)
    row, col = linear_sum_assignment(reward, maximize=True)
    return [(int(i), int(j)) for i, j in zip(row, col, strict=True) if allowed[i, j]]


class Tracker:
    def __init__(self, mode="fixed-010", buffer=30, *, birth_threshold=0.60,
                 confirmation_floor=0.60, low_recovery_gap=0):
        if mode not in ("high-only", "fixed-010", "fixed-015", "adaptive"):
            raise ValueError(f"Unknown mode: {mode}")
        if buffer < 0:
            raise ValueError("Buffer must be non-negative.")
        if not 0.10 <= birth_threshold <= 0.60 or not 0.10 <= confirmation_floor <= 0.60:
            raise ValueError("Birth and confirmation thresholds must be within 0.10-0.60.")
        if low_recovery_gap < 0 or int(low_recovery_gap) != low_recovery_gap:
            raise ValueError("Recovery gap must be a non-negative integer.")
        self.mode = mode
        self.buffer = buffer
        self.birth_threshold = birth_threshold
        self.confirmation_floor = confirmation_floor
        self.low_recovery_gap = low_recovery_gap
        self.frame = 0
        self.next_id = 1
        self.tracks = []

    def score_floor(self, track):
        if self.mode == "fixed-015" or (self.mode == "adaptive" and self.frame - track.last_high >= 3):
            return 0.15
        return 0.10

    def update(self, detections):
        self.frame += 1
        for d in detections:
            if (d.xyxy.shape != (4,) or not np.isfinite(d.xyxy).all()
                    or np.any(d.xyxy[2:] <= d.xyxy[:2]) or not 0 <= d.score <= 1):
                raise ValueError(f"Invalid detection at frame {self.frame}: {d}")
        # A tentative track gets one chance to confirm. The buffer counts
        # missed frames before the current observation becomes available.
        self.tracks = [
            t for t in self.tracks
            if self.frame - t.last_seen - 1 <= (self.buffer if t.confirmed else 0)
        ]
        predictions = {t.id: t.predict() for t in self.tracks}
        high = [d for d in detections if d.score >= 0.60]
        low = [d for d in detections if 0.10 <= d.score < 0.60]
        seen_tracks, used_high, used_low, outputs = set(), set(), set(), []
        def high_stage(group):
            indices = [i for i in range(len(high)) if i not in used_high]
            candidates = [high[i] for i in indices]
            for row, col in high_assign(group, candidates, predictions, .30, [0.60] * len(group)):
                track, detection = group[row], candidates[col]
                track.update(detection, self.frame, high=True)
                seen_tracks.add(track.id)
                used_high.add(indices[col])
                outputs.append(Observation(track.id, detection, "high"))
        confirmed_pool = [t for t in self.tracks if t.confirmed]
        tentative_pool = [t for t in self.tracks if not t.confirmed]
        if POOL_POLICY == "joint":
            high_stage(self.tracks)
        else:
            high_stage(confirmed_pool)
            if POOL_POLICY == "high_priority":
                high_stage(tentative_pool)
        if self.mode != "high-only":
            active = [t for t in self.tracks if t.confirmed and t.last_seen == self.frame - 1 and t.id not in seen_tracks]
            for row, col in assign(active, low, predictions, .50, [self.score_floor(t) for t in active]):
                track, detection = active[row], low[col]
                track.update(detection, self.frame, high=False)
                seen_tracks.add(track.id)
                used_low.add(col)
                outputs.append(Observation(track.id, detection, "low"))
            if POOL_POLICY == "official_order":
                high_stage(tentative_pool)
            # Confirm a newly created track with a second observation when
            # this experiment enables a lower confirmation score.
            if self.confirmation_floor < 0.60:
                tentative = [t for t in self.tracks if not t.confirmed and t.last_seen == self.frame - 1]
                remaining = [i for i in range(len(low)) if i not in used_low]
                candidates = [low[i] for i in remaining]
                for row, col in assign(tentative, candidates, predictions, .50,
                                       [self.confirmation_floor] * len(tentative)):
                    track, detection = tentative[row], candidates[col]
                    track.update(detection, self.frame, high=False)
                    track.confirmed = True
                    seen_tracks.add(track.id)
                    used_low.add(remaining[col])
                    outputs.append(Observation(track.id, detection, "confirmation"))
            # Active tracks get first use of detections. A bounded recovery
            # stage considers only the low-score observations that remain.
            if self.low_recovery_gap:
                lost = [t for t in self.tracks if t.confirmed and t.id not in seen_tracks
                        and 1 <= self.frame - t.last_seen - 1 <= self.low_recovery_gap]
                remaining = [i for i in range(len(low)) if i not in used_low]
                candidates = [low[i] for i in remaining]
                for row, col in recovery_assign(lost, candidates, predictions, .50,
                                       [self.score_floor(t) for t in lost]):
                    track, detection = lost[row], candidates[col]
                    track.update(detection, self.frame, high=False)
                    used_low.add(remaining[col])
                    outputs.append(Observation(track.id, detection, "recovery"))
        for col, detection in enumerate(high):
            if col not in used_high:
                if detection.score < EXPERIMENT_BIRTH_FLOOR:
                    continue
                newborn = Track(self.next_id, detection, self.frame)
                self.tracks.append(newborn)
                self.next_id += 1
                if EXPERIMENT_FIRST_FRAME and self.frame == 1:
                    newborn.confirmed = True
                    outputs.append(Observation(newborn.id, detection, "birth_first_frame"))
        if self.birth_threshold < 0.60 and self.mode != "high-only":
            for col, detection in enumerate(low):
                if col not in used_low and detection.score >= self.birth_threshold:
                    self.tracks.append(Track(self.next_id, detection, self.frame))
                    self.next_id += 1
        return sorted(outputs, key=lambda o: o.track_id)

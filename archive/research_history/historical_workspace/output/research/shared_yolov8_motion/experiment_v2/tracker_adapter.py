"""Association-centre override around the unchanged project F1 tracker.

The original Kalman predict runs exactly once per frame. Its state/covariance
are not overwritten by the network. Only the returned matching box is shifted.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'modular_bytetrack'
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'ambiguity_recovery'))
sys.path.insert(0, str(PROJECT / 'lost_size_study'))
from size_tracker import Tracker as BaseTracker, Config


class Tracker(BaseTracker):
    def update(self, detections, centers=None):
        centers = {} if centers is None else centers
        originals = []
        for track in self.tracks:
            original = track.filter.predict
            originals.append((track.filter, original))
            def predict(original=original, tid=track.id):
                box = original()
                if tid in centers:
                    target = np.asarray(centers[tid], dtype=float)
                    if not np.isfinite(target).all():
                        raise ValueError('Nonfinite learned centre')
                    delta = target - (box[:2] + box[2:]) / 2
                    box = box + np.tile(delta, 2)
                return box
            track.filter.predict = predict
        try:
            return super().update(detections)
        finally:
            for kalman, original in originals:
                kalman.predict = original


def create(fps):
    return Tracker(Config(max_missed=int(fps), low_recovery_gap=1, hold_lost_size=True))

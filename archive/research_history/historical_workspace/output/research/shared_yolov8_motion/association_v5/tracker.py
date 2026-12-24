"""Own F1 policy with optional late recovery; existing stages stay unchanged."""
from dataclasses import dataclass, field
import numpy as np
from kalman import KalmanFilter
from assignment import iou_matrix, match_overlaps
from matching_geometry import hold_observed_size
from size_tracker import Config
import features


@dataclass
class Track:
    id: int
    box: np.ndarray
    filter: object
    last_seen: int
    confirmed: bool
    state: str = 'tracked'
    history: list = field(default_factory=list)
    vector: object = None


class Tracker:
    def __init__(self, fps, mode='off', scorer=None, bias=0., observer=None):
        self.config = Config(max_missed=int(fps), low_recovery_gap=1, hold_lost_size=True)
        self.fps, self.mode, self.scorer, self.bias, self.observer = fps, mode, scorer, bias, observer
        self.frame, self.next_id = 0, 1
        self.tracks, self.events, self.extra_events = [], [], []

    def update(self, detections, vectors):
        d = np.asarray(detections, dtype=float).reshape(-1, 5)
        vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, 64)
        assert len(d) == len(vectors) and np.isfinite(d).all() and np.isfinite(vectors).all()
        self.frame += 1
        cfg = self.config
        self.tracks = [t for t in self.tracks if self.frame - t.last_seen - 1 <= (cfg.max_missed if t.confirmed else 0)]
        predictions = {t.id: t.filter.predict() for t in self.tracks}
        for t in self.tracks:
            if t.confirmed and t.state == 'lost':
                predictions[t.id] = hold_observed_size(predictions[t.id], t.box)
        high = np.flatnonzero(d[:, 4] >= cfg.high).tolist()
        low = np.flatnonzero((d[:, 4] >= cfg.low) & (d[:, 4] < cfg.high)).tolist()
        used_tracks, used_dets, outputs = set(), set(), []
        def update_track(t, k, stage, overlap):
            elapsed = self.frame - t.last_seen
            t.filter.update(d[k, :4])
            t.history.append((self.frame, d[k, :4].copy(), float(d[k, 4])))
            t.vector = vectors[k].copy()
            t.box, t.last_seen, t.confirmed, t.state = d[k, :4].copy(), self.frame, True, 'tracked'
            used_tracks.add(t.id); used_dets.add(k)
            outputs.append([self.frame, t.id, *t.box, float(d[k, 4])])
            self.events.append(dict(frame=self.frame, track_id=t.id, det_index=k, stage=stage, IoU=float(overlap), elapsed=elapsed))
        def stage(pool, indices, minimum, name):
            if not pool or not indices:
                return
            overlap = iou_matrix([predictions[t.id] for t in pool], d[indices, :4])
            for i, j in match_overlaps(overlap, minimum, cfg.assignment):
                update_track(pool[i], indices[j], name, overlap[i, j])
        stage([t for t in self.tracks if t.confirmed], high, cfg.high_iou, 'high')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and t.last_seen == self.frame - 1], low, cfg.low_iou, 'low')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and 1 <= self.frame - t.last_seen - 1 <= 1],
              [k for k in low if k not in used_dets], cfg.low_iou, 'recovery')
        stage([t for t in self.tracks if not t.confirmed], [k for k in high if k not in used_dets], cfg.high_iou, 'confirmation')
        pool = [t for t in self.tracks if t.confirmed and t.id not in used_tracks and
                len(t.history) >= 2 and 2 <= self.frame - t.last_seen <= 8]
        indices = [k for k in high + low if k not in used_dets]
        inputs = features.build(self, pool, indices, predictions, d, vectors)
        if pool and self.observer is not None:
            self.observer(self, pool, inputs, d)
        if self.mode != 'off':
            for i, j, advantage in features.assign(inputs, self.scorer, self.bias):
                t, k = pool[i], indices[j]
                self.extra_events.append(dict(frame=self.frame, track_id=t.id, det_index=k,
                                               advantage=advantage, elapsed=self.frame - t.last_seen))
                update_track(t, k, 'extra', inputs['overlap'][i, j])
        self.tracks = [t for t in self.tracks if t.confirmed]
        for t in self.tracks:
            if t.id not in used_tracks:
                t.state = 'lost'
        for k in high:
            if k in used_dets:
                continue
            box = d[k, :4].copy()
            t = Track(self.next_id, box, KalmanFilter(box), self.frame, self.frame == 1,
                      history=[(self.frame, box.copy(), float(d[k, 4]))], vector=vectors[k].copy())
            self.next_id += 1
            self.tracks.append(t)
            self.events.append(dict(frame=self.frame, track_id=t.id, det_index=k, stage='birth', IoU=''))
            if t.confirmed:
                outputs.append([self.frame, t.id, *box, float(d[k, 4])])
        assert len({q[1] for q in outputs}) == len(outputs)
        return outputs

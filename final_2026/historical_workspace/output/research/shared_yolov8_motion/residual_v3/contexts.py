"""GT-free KF context construction, shared by collection and real inference."""
import settings as s
import numpy as np


def next_prediction(kalman):
    height = max(kalman.x[3], 1.)
    q = np.diag((height * np.array([.05] * 4 + [.00625] * 4)) ** 2)
    return kalman.F @ kalman.x, kalman.F @ kalman.P @ kalman.F.T + q


def normalized(box, tr):
    b = np.asarray(box, dtype=float).copy()
    b[[0, 2]] = (b[[0, 2]] * tr['sx'] + tr['left']) / s.SIZE
    b[[1, 3]] = (b[[1, 3]] * tr['sy'] + tr['top']) / s.SIZE
    return b


def describe(track, observations, frame, fps, tr):
    history = observations[track.id]
    previous = track.box.copy()
    wh = previous[2:] - previous[:2]
    x, p = next_prediction(track.filter)
    kfbox = np.r_[x[:2] - np.maximum(x[2:4], 1.) / 2,
                  x[:2] + np.maximum(x[2:4], 1.) / 2]
    norm = normalized(previous, tr)
    c, nwh = (norm[:2] + norm[2:]) / 2, norm[2:] - norm[:2]
    old_center = (previous[:2] + previous[2:]) / 2
    elapsed = frame - track.last_seen
    before, latest = history[-2:]
    observed_velocity = ((latest['box'][:2] + latest['box'][2:]) / 2 -
                         (before['box'][:2] + before['box'][2:]) / 2) / (latest['frame'] - before['frame']) / wh
    context = np.r_[c, nwh, (x[:2] - old_center) / wh, x[4:6] / wh,
                    np.sqrt(np.maximum(np.diag(p)[:2], 0)) / wh,
                    np.log(np.maximum(x[2:4], 1.) / wh), elapsed / fps, elapsed / 8,
                    latest['score'], np.log1p(len(history)), observed_velocity]
    assert len(context) == len(s.NAMES) and np.isfinite(context).all()
    return dict(previous_boxes=norm.astype(np.float32),
                kf_boxes=normalized(kfbox, tr).astype(np.float32),
                context=context.astype(np.float32), source_box=previous,
                kf_center=x[:2].copy(), source_frame=track.last_seen, elapsed=elapsed)


def observe(tracker, boxes, histories):
    lookup = {e['track_id']: e['det_index'] for e in tracker.events if e['frame'] == tracker.frame}
    for t in tracker.tracks:
        if t.last_seen != tracker.frame:
            continue
        h = histories.setdefault(t.id, [])
        if h and h[-1]['frame'] == tracker.frame:
            continue
        h.append(dict(frame=tracker.frame, box=t.box.copy(), score=float(boxes[lookup[t.id], 4])))


def eligible(tracker, histories, frame, maps=None):
    return [t for t in tracker.tracks if t.confirmed and len(histories.get(t.id, [])) >= 2
            and 1 <= frame - t.last_seen <= 8 and (maps is None or t.last_seen in maps)]

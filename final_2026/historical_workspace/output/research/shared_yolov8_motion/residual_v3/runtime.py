"""GT-free residual centre correction on the actual own-tracker history."""
import settings as s
import contexts
import torch
import numpy as np


def correction_centers(model, tracker, histories, maps, current, transform, fps, alpha=1.):
    if alpha == 0:
        return {}, []
    frame = tracker.frame + 1
    tracks = contexts.eligible(tracker, histories, frame, maps)
    if not tracks:
        return {}, []
    descriptions = [contexts.describe(t, histories, frame, fps, transform) for t in tracks]
    source_frames = sorted({t.last_seen for t in tracks})
    old = torch.cat([maps[f] for f in source_frames])
    indices = torch.tensor([source_frames.index(t.last_seen) for t in tracks])
    def tensor(name):
        return torch.from_numpy(np.stack([d[name] for d in descriptions])).float()
    delta = model.correction(old, current, tensor('previous_boxes'), tensor('kf_boxes'), tensor('context'), indices)
    delta = delta.cpu().numpy() * alpha
    assert np.isfinite(delta).all() and (np.abs(delta) <= .250001).all()
    centers, audit = {}, []
    for track, descriptor, value in zip(tracks, descriptions, delta):
        wh = track.box[2:] - track.box[:2]
        center = descriptor['kf_center'] + value * wh
        # Exact baseline dispatch: never reconstruct/round a zero-shift box.
        if np.any(value != 0):
            centers[track.id] = center
        audit.append(dict(frame=frame, track_id=track.id, elapsed=descriptor['elapsed'],
                          dx=float(value[0]), dy=float(value[1]),
                          correction_pixels=float(np.linalg.norm(value * wh))))
    return centers, audit

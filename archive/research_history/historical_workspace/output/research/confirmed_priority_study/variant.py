"""Priority-only ablations of the existing three-hit low-birth tracker."""
import importlib.util
from pathlib import Path
import sys
import types

BASE = Path(__file__).resolve().parents[1]/"persistent_birth_study"
sys.path.insert(0, str(BASE))
spec = importlib.util.spec_from_file_location("priority_birth_source", BASE/"tracker_variant.py")
birth = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = birth
spec.loader.exec_module(birth)
VARIANTS = ("recover_gap1", "persistent3", "high_priority3", "full_priority3")


def create(variant, buffer):
    if variant == "recover_gap1":
        return birth.create(variant, buffer)
    if variant not in VARIANTS:
        raise ValueError(variant)
    tracker = birth.create("persistent3", buffer)
    module = sys.modules[tracker.__class__.__module__]
    plain_assign = module.assign
    tracker.priority_events = []

    def assign(tracks, detections, predictions, min_iou, min_scores):
        if min_iou != .30 or not tracks or not detections:
            return plain_assign(tracks, detections, predictions, min_iou, min_scores)
        joint = plain_assign(tracks, detections, predictions, min_iou, min_scores)
        confirmed = [r for r, t in enumerate(tracks) if t.confirmed]
        tentative = [r for r, t in enumerate(tracks) if not t.confirmed]
        first = plain_assign([tracks[r] for r in confirmed], detections, predictions,
                             min_iou, [min_scores[r] for r in confirmed])
        first = [(confirmed[r], c) for r, c in first]
        reserved = {c for _, c in first}
        remaining = [c for c in range(len(detections)) if c not in reserved]
        second = plain_assign([tracks[r] for r in tentative], [detections[c] for c in remaining],
                              predictions, min_iou, [min_scores[r] for r in tentative])
        protected = first+[(tentative[r], remaining[c]) for r, c in second]
        counterfactual_confirmed = {c: tracks[r].id for r, c in first}
        for r, c in joint:
            if not tracks[r].confirmed and c in counterfactual_confirmed:
                tracker.priority_events.append(dict(frame=tracker.frame, pending_track=tracks[r].id,
                    confirmed_track=counterfactual_confirmed[c], detection_score=detections[c].score,
                    context="Joint high matching would give this box to a tentative track; confirmed-only matching would give it to a confirmed track."))
        return joint if variant == "persistent3" else protected

    module.assign = assign
    if variant == "full_priority3":
        # Rebuild the identical three-hit update, moving only low recovery
        # ahead of tentative low confirmation. Track subclass and all gates stay.
        code = (birth.PROJECT/"tracker.py").read_text()
        code = birth.replace(code,
            "tentative = [t for t in self.tracks if not t.confirmed and t.last_seen == self.frame - 1]",
            "tentative = [t for t in self.tracks if not t.confirmed and t.low_born and t.last_seen == self.frame - 1]")
        code = birth.replace(code, "                    track.confirmed = True",
                             "                    track.confirmed = track.birth_hits >= track.required_hits")
        code = birth.replace(code, "        return sorted(outputs, key=lambda o: o.track_id)",
            "        confirmed_ids = {t.id for t in self.tracks if t.confirmed}\n"
            "        return sorted([o for o in outputs if o.track_id in confirmed_ids], key=lambda o: o.track_id)")
        a = code.index("            # Confirm a newly created track")
        b = code.index("            # Active tracks get first use")
        c = code.index("        for col, detection in enumerate(high):", b)
        code = code[:a]+code[b:c]+code[a:b]+code[c:]
        namespace = dict(module.__dict__)
        exec(compile(code, str(birth.PROJECT/"tracker.py"), "exec"), namespace)
        namespace["Track"] = module.Track
        namespace["assign"] = assign
        tracker.update = types.MethodType(namespace["Tracker"].update, tracker)
    return tracker


def controls():
    import numpy as np
    box = np.array([100., 100., 140., 220.])
    def run(name, high_last):
        tracker = create(name, 25)
        sequence = [(box, .9), (box, .9), (box+np.array([16,0,16,0]), .2),
                    (box+np.array([16 if high_last else 8,0,16 if high_last else 8,0]), .9 if high_last else .2)]
        for b, score in sequence:
            obs = tracker.update([birth.original.Detection(b.copy(), score)])
        return tracker, obs
    for name in ("persistent3", "high_priority3", "full_priority3"):
        tracker, high = run(name, True)
        assert [o.track_id for o in high] == ([] if name == "persistent3" else [1])
        assert len(tracker.priority_events) == 1
        _, low = run(name, False)
        assert [o.track_id for o in low] == ([1] if name == "full_priority3" else [])
    for name in VARIANTS[1:]:
        t = create(name, 25)
        lengths = []
        for _ in range(4):
            lengths.append(len(t.update([birth.original.Detection(box.copy(), .2)])))
        assert lengths == [0, 0, 1, 1]
    return True

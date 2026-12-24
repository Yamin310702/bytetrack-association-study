"""Isolated low-score birth/confirmation ablations of the user's tracker."""
import importlib.util
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1] / "custom_opencv_tracker"
sys.path.insert(0, str(PROJECT))
import tracker as original

VARIANTS = ("recover_gap1", "birth015_highconfirm", "persistent2", "persistent3")


def replace(code, before, after):
    assert code.count(before) == 1, before
    return code.replace(before, after, 1)


def create(variant, buffer):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "recover_gap1":
        return original.Tracker("adaptive", buffer=buffer, low_recovery_gap=1)
    path = PROJECT / "tracker.py"
    name = "persistent_birth_" + variant
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    code = path.read_text()
    code = replace(code,
        "tentative = [t for t in self.tracks if not t.confirmed and t.last_seen == self.frame - 1]",
        "tentative = [t for t in self.tracks if not t.confirmed and t.low_born and t.last_seen == self.frame - 1]")
    code = replace(code, "                    track.confirmed = True",
                   "                    track.confirmed = track.birth_hits >= track.required_hits")
    code = replace(code, "        return sorted(outputs, key=lambda o: o.track_id)",
                   "        confirmed_ids = {t.id for t in self.tracks if t.confirmed}\n"
                   "        return sorted([o for o in outputs if o.track_id in confirmed_ids], key=lambda o: o.track_id)")
    exec(compile(code, str(path), "exec"), module.__dict__)
    required = 3 if variant == "persistent3" else 2
    parent = module.Track

    class PersistentTrack(parent):
        def __init__(self, track_id, detection, frame):
            super().__init__(track_id, detection, frame)
            self.low_born = detection.score < .60
            self.birth_hits = 1
            self.required_hits = required if self.low_born else 2

        def update(self, detection, frame, *, high):
            was_confirmed = self.confirmed
            self.birth_hits = self.birth_hits + 1 if frame-self.last_seen == 1 else 1
            super().update(detection, frame, high=high)
            if self.low_born and not was_confirmed:
                self.confirmed = self.birth_hits >= self.required_hits

    module.Track = PersistentTrack
    floor = .60 if variant == "birth015_highconfirm" else .15
    return module.Tracker("adaptive", buffer=buffer, low_recovery_gap=1,
                          birth_threshold=.15, confirmation_floor=floor)

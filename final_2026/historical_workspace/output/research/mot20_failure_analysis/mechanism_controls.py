"""Small synthetic interventions illustrating distinct tracker mechanisms."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "custom_opencv_tracker"
sys.path.insert(0, str(PROJECT))
from tracker import Tracker, Detection


def sequence(scores):
    tracker = Tracker("adaptive", buffer=25, low_recovery_gap=1)
    box = np.array([100., 100., 140., 220.])
    frames = []
    for frame, score in enumerate(scores, 1):
        obs = tracker.update([] if score is None else [Detection(box.copy(), score)])
        frames.append(dict(frame=frame, score=score, outputs=len(obs), stages=[o.stage for o in obs],
                           track_ids=[o.track_id for o in obs], retained_tracks=len(tracker.tracks)))
    return tracker, frames


def main():
    cases = {}
    _, frames = sequence([.2]*12)
    assert sum(f["outputs"] for f in frames) == 0
    cases["low_score_only_no_birth"] = frames
    _, frames = sequence([.9, .9]+[.2]*10)
    assert sum(f["outputs"] for f in frames) == 11
    cases["two_high_score_seeds_then_identical_low_boxes"] = frames
    _, frames = sequence([.9, .9, None, .2])
    assert frames[-1]["stages"] == ["recovery"]
    cases["one_missed_frame_recovers"] = frames
    _, frames = sequence([.9, .9, None, None, .2])
    assert frames[-1]["outputs"] == 0 and frames[-1]["retained_tracks"] == 1
    cases["two_missed_frames_retained_but_low_gap_ineligible"] = frames
    tracker, frames = sequence([.9, .9]+[None]*27)
    assert not tracker.tracks
    cases["confirmed_track_expires_after_buffer"] = frames
    tracker, _ = sequence([.9, .9])
    # A deliberate synthetic state intervention: wrong horizontal velocity.
    tracker.tracks[0].filter.statePost[4, 0] = 100.
    obs = tracker.update([Detection(np.array([100., 100., 140., 220.]), .2)])
    assert not obs and tracker.tracks[0].confirmed
    cases["deliberately_wrong_velocity_fails_gate"] = dict(outputs=0, confirmed_track_retained=True,
        explanation="Last observed box equals the current detection, but injected velocity shifts the prediction away.")
    target = HERE / "support_study/mechanism_controls.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(dict(all_six_controls_passed=True,
        scope="Synthetic mechanism checks, not MOT20 improvement experiments.", cases=cases), indent=2)+"\n")
    print("PASS: all six synthetic mechanism controls. Saved", target)


if __name__ == "__main__":
    main()

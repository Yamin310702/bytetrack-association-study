"""Behavior tests for ambiguity, identity retention and unchanged active priority."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ambiguity import recovery_mask
from recovery_tracker import Tracker, Config
from modular_tracker import Tracker as Original, Config as OriginalConfig


def main():
    assert recovery_mask([[.72, .31]], .5, .1)[0].tolist() == [[True, False]]
    assert not recovery_mask([[.62, .60]], .5, .1)[0].any()
    assert not recovery_mask([[.62], [.60]], .5, .1)[0].any()
    assert not recovery_mask([[.6, .6]], .5, .1)[0].any()
    # Below-gate rival still matters: .51-.49=.02, not .51-0.
    assert not recovery_mask([[.51, .49]], .5, .1)[0].any()
    assert recovery_mask([[.6]], .5, .1)[0][0, 0]
    assert recovery_mask(np.empty((0, 2)), .5, .1)[0].shape == (0, 2)
    assert recovery_mask([[.62, .60]], .5, None)[0].all()
    high = [[0, 0, 20, 60, .9]]
    low = [[0, 0, 20, 60, .2]]
    base = Tracker(Config(low_recovery_gap=0))
    gap = Tracker(Config(low_recovery_gap=1))
    safe = Tracker(Config(low_recovery_gap=1, recovery_margin=.1))
    for t in [base, gap, safe]:
        assert t.update(high)[0][1] == 1
        assert t.update([]) == []
    assert base.update(low) == []
    assert gap.update(low)[0][1] == safe.update(low)[0][1] == 1
    # Two equally plausible boxes: naive recovery chooses one; safe rule abstains.
    a = Tracker(Config(low_recovery_gap=1))
    b = Tracker(Config(low_recovery_gap=1, recovery_margin=.1))
    for t in [a, b]:
        t.update(high); t.update([])
    assert len(a.update(low + low)) == 1
    assert b.update(low + low) == []
    assert len(b.tracks) == 1 and b.tracks[0].id == 1
    assert b.update(high)[0][1] == 1  # abstaining preserves later high recovery
    # Active track gets first use even when an identical older lost track competes.
    t = Tracker(Config(low_recovery_gap=1, recovery_margin=.1))
    t.update(high + high)
    t.tracks[0].last_seen = 0
    assert t.update(low)[0][1] == 2 and t.events[-1]['stage'] == 'low'
    # Random stream: gap0 adapter exactly preserves original outputs and KF states.
    rng = np.random.default_rng(28)
    old, new = Original(OriginalConfig()), Tracker(Config())
    for _ in range(100):
        n = int(rng.integers(0, 8)); xy = rng.uniform(0, 100, (n, 2))
        detections = np.c_[xy, xy + [20, 60], rng.uniform(.1, 1, n)]
        assert old.update(detections) == new.update(detections)
        for x, y in zip(old.tracks, new.tracks, strict=True):
            assert x.id == y.id and np.array_equal(x.filter.x, y.filter.x)
            assert np.array_equal(x.filter.P, y.filter.P)
    checks = dict(row_and_column_ambiguity=True, ties_rejected=True,
                  below_gate_competitors_count=True, no_rival_supported=True,
                  gap1_identity_retained=True, ambiguous_recovery_abstains=True,
                  abstention_allows_later_high_relink=True, active_low_priority=True,
                  random100_gap0_outputs_and_states_exact=True)
    (HERE / 'test_checks.json').write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()

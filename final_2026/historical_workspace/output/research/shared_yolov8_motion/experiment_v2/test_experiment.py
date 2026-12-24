import json
import numpy as np
import common as a
import torch
from tracker_adapter import create, BaseTracker, Config


def main():
    torch.set_num_threads(4)
    torch.manual_seed(a.SEED)
    model = a.SharedMotionModel().eval()
    images = torch.rand(2, 3, a.SIZE, a.SIZE)
    boxes = torch.tensor([[.1, .1, .3, .6], [.6, .2, .7, .6]])
    dt = torch.tensor([1 / 30, 4 / 30])
    with torch.no_grad():
        paired = model(images, boxes, dt)['displacement']
        maps = model.features[0]
        cached = model.motion_from_p3(maps[:1], maps[1:], boxes, dt)
    torch.testing.assert_close(paired, cached, rtol=0, atol=0)
    # Real F1 replay and archived file: zero-override adapter must be identical.
    scene = 'MOT17-02-FRCNN'
    cache = a.DETECTOR / 'results/cache' / (scene + '.npz')
    raw = np.load(cache)
    adapter = create(30)
    baseline = BaseTracker(Config(max_missed=30, low_recovery_gap=1, hold_lost_size=True))
    exported = []
    for f, (start, end) in enumerate(zip(raw['offsets'][:-1], raw['offsets'][1:]), 1):
        left, right = adapter.update(raw['boxes'][start:end]), baseline.update(raw['boxes'][start:end])
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        for _, tid, x, y, r, b, score in left:
            exported.append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
        for t, u in zip(adapter.tracks, baseline.tracks):
            np.testing.assert_array_equal(t.filter.x, u.filter.x)
            np.testing.assert_array_equal(t.filter.P, u.filter.P)
    archive = a.ROOT / 'modular_bytetrack/lost_size_study/results/MOT17/trackers/F1_lost_size_hold/data' / (scene + '.txt')
    np.testing.assert_array_equal(np.asarray(exported), np.loadtxt(archive, delimiter=','))
    # A pure association override must not write network coordinates into KF x/P.
    one, two = create(30), create(30)
    detection = [[10, 10, 30, 70, .9]]
    one.update(detection)
    two.update(detection)
    one.update([], {1: [999., 999.]})
    two.update([])
    np.testing.assert_array_equal(one.tracks[0].filter.x, two.tracks[0].filter.x)
    np.testing.assert_array_equal(one.tracks[0].filter.P, two.tracks[0].filter.P)
    one.update([])  # restored bound predict does not recurse
    checks = dict(cached_motion_equals_paired_forward=True,
                  all299_real_F1_frames_and_archived_exports_exact=True,
                  F1_states_and_covariances_exact=True,
                  association_override_does_not_write_KF_state_or_covariance=True,
                  predict_method_restored=True)
    a.save(a.OUT / 'adapter_checks.json', checks)
    print(checks)


if __name__ == '__main__':
    main()

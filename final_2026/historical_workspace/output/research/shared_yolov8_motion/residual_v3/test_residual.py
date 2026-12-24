"""Zero identity, genuine gradient flow, no target inputs, KF/covariance checks."""
import copy
import json
import settings as s
import contexts
import runtime
import dataset
from residual_model import ResidualModel
import numpy as np
import torch


def norm(loss, parameters):
    gradients = torch.autograd.grad(loss, [p for p in parameters if p.requires_grad],
                                    allow_unused=True, retain_graph=True)
    return sum(g.detach().double().square().sum().item() for g in gradients if g is not None) ** .5


def main():
    s.freeze()
    torch.set_num_threads(4)
    torch.manual_seed(s.SEEDS[0])
    scaler = json.loads((s.OUT / 'scaler.json').read_text())
    model = ResidualModel(scaler['mean'], scaler['std']).train()
    b = dataset.load(dataset.records('train')[0]['path'])
    out = model(b)
    assert torch.count_nonzero(out['delta']) == 0
    loss = model.residual_loss(out['delta'], b['target'])
    initial_motion_backbone = norm(loss, list(model.detector.model[:10].parameters()))
    assert initial_motion_backbone == 0  # expected for exactly zero output weights
    assert norm(loss, list(model.residual_head[-1].parameters())) > 0
    optimizer = torch.optim.SGD(model.head_parameters(), lr=.001)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    result = model(b)
    loss = model.residual_loss(result['delta'], b['target'])
    trained_motion_backbone = norm(loss, list(model.detector.model[:10].parameters()))
    trained_motion_neck = norm(loss, list(model.detector.model[10:22].parameters()))
    assert trained_motion_backbone > 0 and trained_motion_neck > 0
    assert norm(loss, list(model.detector.model[-1].parameters())) == 0
    assert result['delta'].abs().max() <= .25
    model.eval()
    with torch.no_grad():
        before = model(b)['delta']
        changed = dict(b, target=b['target'] + 123, bboxes=b['bboxes'] * 0, cls=b['cls'] + 27)
        after = model(changed)['delta']
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    # Fresh zero head, real625 cached detections. Dummy feature maps here are
    # unit-test inputs only; result benchmarks use actual image features.
    zero = ResidualModel(scaler['mean'], scaler['std']).eval()
    split = json.loads(s.SPLIT.read_text())
    dummy = torch.zeros(1, 64, 40, 40)
    for scene in s.TEST:
        info = split[scene]
        cache = np.load(s.V2 / 'results/detections/joint' / (scene + '.npz'))
        tracker, maps, histories, rows = s.create(info['fps']), {}, {}, []
        _, transform = s.image_runtime.letterbox(s.DATA / scene / 'img1' / f"{info['first_original_frame']:06d}.jpg")
        for frame, (start, end) in enumerate(zip(cache['offsets'][:-1], cache['offsets'][1:]), 1):
            for t in tracker.tracks:
                mean, covariance = contexts.next_prediction(t.filter)
                other = copy.deepcopy(t.filter)
                other.predict()
                np.testing.assert_array_equal(mean, other.x)
                np.testing.assert_array_equal(covariance, other.P)
            with torch.no_grad():
                centers, _ = runtime.correction_centers(zero, tracker, histories, maps, dummy, transform, info['fps'])
            assert not centers
            boxes = cache['boxes'][start:end]
            for f, tid, x, y, r, bottom, score in tracker.update(boxes, centers):
                rows.append([f, tid, x, y, r - x, bottom - y, score, -1, -1, -1])
            contexts.observe(tracker, boxes, histories)
            maps[frame] = dummy
            maps = {f: v for f, v in maps.items() if frame - f < 8}
        archive = np.loadtxt(s.V2 / 'results/MOT17/trackers/joint_KF/data' / (scene + '.txt'), delimiter=',')
        np.testing.assert_array_equal(np.asarray(rows), archive)
    s.save(s.OUT / 'test_checks.json', dict(zero_initial_correction_exact=True,
           all625_real_zero_head_exports_equal_v2_joint_KF=True,
           predicted_KF_mean_and_covariance_exact=True,
           current_GT_target_changes_do_not_change_predictions=True,
           motion_backbone_gradient_at_zero_head=initial_motion_backbone,
           motion_backbone_gradient_after_head_step=trained_motion_backbone,
           motion_neck_gradient_after_head_step=trained_motion_neck,
           motion_does_not_update_detection_head=True, correction_bound=.25,
           zero_test_uses_dummy_features_only_for_zero_identity=True))
    print('Residual tests PASS', flush=True)


if __name__ == '__main__':
    main()

import json
import protocol as p
from tracker import Tracker
from features import assign
from network import AssociationNet, listwise, loss, fit_scaler
import torch
import numpy as np


def main():
    p.freeze()
    torch.set_num_threads(4)
    groups = json.loads((p.OUT / 'groups.json').read_text())
    train = [g for g in groups if g['partition'] == 'train']
    assert all(g['status'].startswith('positive') or g['status'] == 'verified_no_match' for g in groups)
    assert all(all(v == 0 for v in g['labels']) for g in groups if g['status'] == 'verified_no_match')
    logits = torch.tensor([[0., 100., -1.]], requires_grad=True)
    masked = listwise(logits, torch.tensor([0.]), torch.tensor([[1, -1, 0]]))
    masked.sum().backward()
    assert logits.grad[0, 1] == 0 and masked.item() < 2
    empty = dict(allowed=np.ones((2, 1), bool), overlap=np.array([[.2], [.3]]))
    choice = assign(empty)
    assert len(choice) == 1 and choice[0][:2] == (1, 0)
    assert not assign(dict(allowed=np.ones((1, 1), bool), overlap=np.array([[.05]])))
    scaler = fit_scaler(train)
    p.save(p.OUT / 'scaler.json', scaler)
    nets = {}
    for kind, expected in [('geometry', 1218), ('visual_pair', 3282)]:
        model = AssociationNet(kind, scaler)
        assert sum(v.numel() for v in model.parameters()) == expected
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        before = model.pair_head[-1].weight.detach().clone()
        for _ in range(3):
            optimizer.zero_grad(); value = loss(model, train[:8]).mean(); value.backward(); optimizer.step()
        assert not torch.equal(before, model.pair_head[-1].weight)
        nets[kind] = AssociationNet(kind, scaler).scorer()
    split = json.loads(p.SPLIT.read_text())
    exact = {}
    for scene in p.TEST:
        info = split[scene]
        cache = np.load(p.prior.V3 / 'results/tracking/evaluation/detections/warm' / (scene + '.npz'))
        count = [0]
        def observer(*args):
            count[0] += 1
            return 'ignored'
        trackers = dict(off=Tracker(info['fps'], observer=observer), heuristic=Tracker(info['fps'], mode='heuristic'),
                        geometry=Tracker(info['fps'], mode='neural', scorer=nets['geometry']),
                        visual_pair=Tracker(info['fps'], mode='neural', scorer=nets['visual_pair']))
        exports = {k: [] for k in trackers}
        for frame, (start, end) in enumerate(zip(cache['offsets'][:-1], cache['offsets'][1:]), 1):
            boxes = cache['boxes'][start:end]
            vectors = np.ones((len(boxes), 64), np.float32) / 8
            for name, tracker in trackers.items():
                for f, tid, x, y, r, b, score in tracker.update(boxes, vectors):
                    exports[name].append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
            for name in ['geometry', 'visual_pair']:
                for t, other in zip(trackers[name].tracks, trackers['heuristic'].tracks):
                    np.testing.assert_array_equal(t.filter.x, other.filter.x)
                    np.testing.assert_array_equal(t.filter.P, other.filter.P)
        reference = np.loadtxt(p.prior.V3 / 'results/tracking/evaluation/MOT17/trackers/warm_KF/data' / (scene + '.txt'), delimiter=',')
        np.testing.assert_array_equal(np.asarray(exports['off']), reference)
        for name in ['geometry', 'visual_pair']:
            np.testing.assert_array_equal(np.asarray(exports[name]), np.asarray(exports['heuristic']))
        assert count[0] > 0
        exact[scene] = True
    p.save(p.OUT / 'test_checks.json', dict(all625_F1_exports_exact=exact,
          observer_return_does_not_change_baseline=True, zero_heads_equal_heuristic_exports_and_KF_states=True,
          unknown_logits_excluded_and_zero_gradient=True, fully_labelled_no_match_only=True,
          contested_detection_one_to_one=True, negative_advantage_left_unmatched=True,
          actual_training_updates=True, parameters=dict(geometry=1218, visual_pair=3282),
          dummy_vectors_only_in_zero_head_identity_test=True))
    print('Association tests PASS', flush=True)


if __name__ == '__main__':
    main()

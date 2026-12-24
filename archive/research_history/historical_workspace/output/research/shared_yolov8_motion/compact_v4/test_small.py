import json
import hashlib
import config as c
from small_model import SmallResidual, pool_visual, save_head, load_head
import torch
import numpy as np


def encoder_hash(model):
    h = hashlib.sha256()
    for name, value in model.detector.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    c.freeze()
    torch.set_num_threads(4)
    torch.manual_seed(c.SEEDS[0])
    visual = pool_visual(torch.arange(1728).float().reshape(1, -1))
    torch.testing.assert_close(visual, (torch.arange(192) * 9 + 4).float()[None])
    source = c.source_data.load(c.source_data.records('train')[0]['path'])
    encoder = c.LargeResidual().eval()
    with torch.no_grad():
        encoder.detector(source['img'])
        p3 = encoder.features[0]
        raw = encoder.visual_features(p3[:1], p3[1:], source['previous_boxes'], source['kf_boxes'], source['context'])
        pooled = pool_visual(raw)
    checks = {}
    for kind, count in [('context_only', 1170), ('compact_visual', 7698)]:
        model = SmallResidual(kind)
        assert sum(p.numel() for p in model.head_parameters()) == count
        assert not any(p.requires_grad for p in model.detector.parameters())
        before_encoder = encoder_hash(model)
        output = model.from_visual(pooled, source['context'])
        assert torch.count_nonzero(output) == 0
        optimizer = torch.optim.SGD(model.head_parameters(), lr=.01)
        for _ in range(3):
            optimizer.zero_grad()
            output = model.from_visual(pooled, source['context'])
            loss = model.residual_loss(output, source['target'])
            loss.backward()
            optimizer.step()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head_parameters())
        assert before_encoder == encoder_hash(model)
        with torch.no_grad():
            normal = model.from_visual(pooled, source['context'])
            shuffled = model.from_visual(torch.roll(pooled, 1, 1), source['context'])
        if kind == 'context_only':
            torch.testing.assert_close(normal, shuffled, rtol=0, atol=0)
        else:
            assert (normal - shuffled).abs().max() > 1e-10
        assert normal.abs().max() <= .25 and torch.isfinite(normal).all()
        checkpoint = c.OUT / 'tests' / (kind + '.pt')
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_head(checkpoint, model, 3, c.SEEDS[0])
        restored, _ = load_head(checkpoint)
        with torch.no_grad():
            torch.testing.assert_close(restored.from_visual(pooled, source['context']), normal, rtol=0, atol=0)
        checks[kind] = dict(parameters=count, actual_head_updates=True, encoder_unchanged=True,
                            visual_invariant=kind == 'context_only', head_checkpoint_reload_exact=True)
    split = json.loads(c.SPLIT.read_text())
    zero_models = {k: SmallResidual(k).eval() for k in c.ARMS}
    for scene in c.TEST:
        info = split[scene]
        path = c.V3 / 'results/tracking/evaluation/detections/warm' / (scene + '.npz')
        cache = np.load(path)
        trackers = {k: c.source.create(info['fps']) for k in c.ARMS}
        histories = {k: {} for k in c.ARMS}
        rows = {k: [] for k in c.ARMS}
        maps, dummy = {}, torch.zeros(1, 64, 40, 40)
        _, tr = c.source.image_runtime.letterbox(c.DATA / scene / 'img1' / f"{info['first_original_frame']:06d}.jpg")
        for frame, (start, end) in enumerate(zip(cache['offsets'][:-1], cache['offsets'][1:]), 1):
            boxes = cache['boxes'][start:end]
            for kind, tracker in trackers.items():
                with torch.no_grad():
                    centers, _ = c.residual_runtime.correction_centers(zero_models[kind], tracker, histories[kind], maps, dummy, tr, info['fps'])
                assert not centers
                for f, tid, x, y, r, b, score in tracker.update(boxes, centers):
                    rows[kind].append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
                c.contexts.observe(tracker, boxes, histories[kind])
            maps[frame] = dummy
            maps = {f: value for f, value in maps.items() if frame - f < 8}
        reference = np.loadtxt(c.V3 / 'results/tracking/evaluation/MOT17/trackers/warm_KF/data' / (scene + '.txt'), delimiter=',')
        for kind in c.ARMS:
            np.testing.assert_array_equal(np.asarray(rows[kind]), reference)
    c.save(c.OUT / 'test_checks.json', dict(models=checks, spatial_pooling_layout_correct=True,
           both_zero_heads_all625_real_exports_exact=True,
           dummy_features_only_in_zero_identity_unit_test=True,
           current_GT_targets_not_forward_inputs=True))
    print('Compact model checks PASS', checks, flush=True)


if __name__ == '__main__':
    main()

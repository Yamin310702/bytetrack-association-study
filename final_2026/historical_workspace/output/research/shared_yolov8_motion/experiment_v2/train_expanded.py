"""Three matched training arms; final epoch fixed before validation/evaluation."""
import time
import common as a
import torch


def datasets():
    specs = a.prepare()
    batches, metadata, skipped = {}, {}, []
    for part, rows in specs.items():
        batches[part], metadata[part] = [], []
        for row in rows:
            try:
                batch, info = a.load_pair(a.DATA, row['scene'], row['frame'], row['gap'], a.SIZE)
            except ValueError as e:
                skipped.append(dict(partition=part, spec=row, reason=str(e)))
                continue
            batches[part].append(batch)
            metadata[part].append(info)
        print(part, 'pairs', len(batches[part]), 'transitions', sum(len(b['previous_boxes']) for b in batches[part]), flush=True)
    a.save(a.OUT / 'data_inventory.json', dict(partitions=metadata, skipped=skipped))
    return batches


def perturb(batch, generator):
    b = dict(batch)
    old = batch['previous_boxes']
    wh = old[:, 2:] - old[:, :2]
    center = (old[:, :2] + old[:, 2:]) / 2
    current_target = center + batch['target_displacement'] * wh
    noisy_center = center + torch.randn(center.shape, generator=generator) * .03 * wh
    noisy_wh = wh * torch.exp(torch.randn(wh.shape, generator=generator) * .03)
    b['previous_boxes'] = torch.cat((noisy_center - noisy_wh / 2, noisy_center + noisy_wh / 2), 1)
    b['target_displacement'] = (current_target - noisy_center) / noisy_wh
    return b


def forward(model, b):
    return model(b['img'], b['previous_boxes'], b['dt_seconds'])


def evaluate_motion(model, batches):
    model.eval()
    sums = dict(squared=0., zero=0., objects=0, detection=0.)
    gaps = {}
    with torch.no_grad():
        for b in batches:
            out = forward(model, b)
            _, det, _, _ = model.losses(b, out, a.MOTION_WEIGHT)
            squared = (out['displacement'] - b['target_displacement']).square().sum(1)
            zero = b['target_displacement'].square().sum(1)
            sums['squared'] += squared.sum().item()
            sums['zero'] += zero.sum().item()
            sums['objects'] += len(squared)
            sums['detection'] += det.item()
    model.train()
    return dict(normalized_endpoint_RMSE=(sums['squared'] / sums['objects']) ** .5,
                zero_displacement_RMSE=(sums['zero'] / sums['objects']) ** .5,
                validation_detection_loss=sums['detection'] / len(batches),
                supervised_objects=sums['objects'])


def main():
    torch.set_num_threads(4)
    batches = datasets()
    for arm in a.ARMS:
        folder = a.OUT / 'models' / arm
        if (folder / 'summary.json').exists():
            print(arm, 'already completed; retained', flush=True)
            continue
        assert not folder.exists(), 'Incomplete arm exists; inspect before resuming'
        folder.mkdir(parents=True)
        torch.manual_seed(a.SEED)
        generator = torch.Generator().manual_seed(a.SEED)
        model = a.SharedMotionModel().train()
        if arm == 'frozen':
            model.detector.requires_grad_(False)
        if arm == 'detector_only':
            model.motion_head.requires_grad_(False)
        groups = [dict(params=[p for p in model.detector.parameters() if p.requires_grad], lr=1e-5),
                  dict(params=[p for p in model.motion_head.parameters() if p.requires_grad], lr=1e-4)]
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        history = []
        initial = evaluate_motion(model, batches['validation'])
        start = time.perf_counter()
        for epoch in range(1, a.EPOCHS + 1):
            totals = [0., 0., 0.]
            for count, index in enumerate(torch.randperm(len(batches['train']), generator=generator).tolist(), 1):
                b = perturb(batches['train'][index], generator)
                optimizer.zero_grad(set_to_none=True)
                result = forward(model, b)
                total, det, motion, _ = model.losses(b, result, a.MOTION_WEIGHT)
                objective = det if arm == 'detector_only' else total
                assert torch.isfinite(objective)
                objective.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 10.)
                assert torch.isfinite(norm)
                optimizer.step()
                for i, value in enumerate((objective, det, motion)):
                    totals[i] += value.item()
                if count % 24 == 0:
                    print(arm, f'epoch{epoch}/{a.EPOCHS}', f'pair{count}/{len(batches["train"])}', flush=True)
            metrics = evaluate_motion(model, batches['validation'])
            row = dict(arm=arm, epoch=epoch,
                       train_objective=totals[0] / count,
                       train_detection_loss=totals[1] / count,
                       train_motion_loss=totals[2] / count, **metrics)
            history.append(row)
            a.write(folder / 'epochs.csv', history)
            print(row, flush=True)
        checkpoint = folder / 'final.pt'
        torch.save(dict(state_dict=model.state_dict(), arm=arm, size=a.SIZE,
                        epoch=a.EPOCHS, seed=a.SEED, plan=a.protocol()), checkpoint)
        a.save(folder / 'summary.json', dict(arm=arm, initial_validation=initial,
               final_validation=history[-1], final_checkpoint_sha256=a.digest(checkpoint),
               selected_by='Fixed final epoch, no score-based checkpoint selection',
               updates=a.EPOCHS * len(batches['train']), seconds=time.perf_counter() - start))
        print(arm, 'COMPLETE', flush=True)


if __name__ == '__main__':
    main()

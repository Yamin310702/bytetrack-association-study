"""Small paired-frame trainer with explicit train/validation manifests.

Example manifests are described in README.md. Full tracking evaluation is separate.
Never use a test manifest for checkpoint selection.
"""
import argparse
import csv
import json
from pathlib import Path

from model import SharedMotionModel, HERE
from data import load_pair, digest
from run import forward
import torch


def load_manifest(path, root, size):
    specs = json.loads(path.read_text())
    batches, metadata, keys = [], [], set()
    for row in specs:
        batch, info = load_pair(root, row['scene'], row['frame'], row.get('gap', 1), size)
        batches.append(batch)
        metadata.append(info)
        keys.update((row['scene'], f) for f in info['frames'])
    assert batches, 'Manifest is empty'
    return batches, metadata, keys


def validate(model, batches):
    model.eval()
    sums = dict(model_squared=0., zero_squared=0., objects=0)
    with torch.no_grad():
        for b in batches:
            result = forward(model, b)
            target = b['target_displacement']
            sums['model_squared'] += (result['displacement'] - target).square().sum().item()
            sums['zero_squared'] += target.square().sum().item()
            sums['objects'] += len(target)
    model.train()
    # Two-axis Euclidean RMS in previous-box units, not pixels or tracking IDF1.
    return dict(normalized_endpoint_RMSE=(sums['model_squared'] / sums['objects']) ** .5,
                zero_displacement_RMSE=(sums['zero_squared'] / sums['objects']) ** .5,
                supervised_objects=sums['objects'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-manifest', type=Path, required=True)
    p.add_argument('--val-manifest', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path.home() / 'Downloads/MOT17/train')
    p.add_argument('--stage', choices=['frozen', 'neck', 'joint'], default='neck')
    p.add_argument('--size', type=int, default=640)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--motion-weight', type=float, default=1.)
    p.add_argument('--seed', type=int, default=20261201)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert args.epochs > 0 and args.motion_weight >= 0
    assert args.stage != 'frozen' or args.motion_weight > 0
    train, train_info, train_keys = load_manifest(args.train_manifest, args.root, args.size)
    val, val_info, val_keys = load_manifest(args.val_manifest, args.root, args.size)
    assert not train_keys.intersection(val_keys), 'Train/validation share image frames'
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = SharedMotionModel().train()
    if args.stage == 'frozen':
        model.detector.requires_grad_(False)
    elif args.stage == 'neck':
        for layer in list(model.detector.model)[:10]:
            layer.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {'params': [x for x in model.detector.parameters() if x.requires_grad], 'lr': 1e-5},
        {'params': model.motion_head.parameters(), 'lr': 1e-4}], weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    history, best, selected_epoch = [], float('inf'), 0
    initial = validate(model, val)
    for epoch in range(1, args.epochs + 1):
        losses = []
        for i in torch.randperm(len(train), generator=generator).tolist():
            b = train[i]
            optimizer.zero_grad(set_to_none=True)
            result = forward(model, b)
            total, det, motion, _ = model.losses(b, result, args.motion_weight)
            assert torch.isfinite(total)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            assert torch.isfinite(norm)
            optimizer.step()
            losses.append((total.item(), det.item(), motion.item()))
        metrics = validate(model, val)
        row = dict(epoch=epoch, train_joint_loss=sum(x[0] for x in losses) / len(losses),
                   train_detection_loss=sum(x[1] for x in losses) / len(losses),
                   train_motion_loss=sum(x[2] for x in losses) / len(losses), **metrics)
        history.append(row)
        if metrics['normalized_endpoint_RMSE'] < best:
            best, selected_epoch = metrics['normalized_endpoint_RMSE'], epoch
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch,
                            stage=args.stage, size=args.size,
                            validation=metrics), args.output / 'best.pt')
        print(row, flush=True)
    with (args.output / 'epochs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    report = dict(stage=args.stage, epochs=args.epochs, seed=args.seed, size=args.size,
                  motion_weight=args.motion_weight, train=train_info, validation=val_info,
                  train_validation_frames_disjoint=True,
                  train_validation_scenes_disjoint=not ({x[0] for x in train_keys} & {x[0] for x in val_keys}),
                  initial_validation=initial, selected_epoch=selected_epoch,
                  best_validation_normalized_endpoint_RMSE=best,
                  test_evaluation=False, tracking_evaluation=False,
                  manifest_sha256=dict(train=digest(args.train_manifest), validation=digest(args.val_manifest)),
                  checkpoint_sha256=digest(args.output / 'best.pt'),
                  caution='Validation selects epoch; this is not an independent test result. No ID improvement claim.')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

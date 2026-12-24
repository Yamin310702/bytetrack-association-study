"""Real-image gradient audit and a deliberately small optimization smoke test.

This is not a tracking benchmark, full training run, or evidence of improvement.
"""
import argparse
import csv
import json
from pathlib import Path
import time

from model import SharedMotionModel, HERE
from data import load_pair, digest
import torch
import ultralytics


def forward(model, batch):
    return model(batch['img'], batch['previous_boxes'], batch['dt_seconds'])


def gradient_norms(loss, groups):
    names, params = [], []
    for name, values in groups.items():
        for p in values:
            if p.requires_grad:
                names.append(name)
                params.append(p)
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    squared = {name: 0. for name in groups}
    for name, grad in zip(names, grads):
        if grad is not None:
            assert torch.isfinite(grad).all()
            squared[name] += grad.detach().double().square().sum().item()
    return {name: value ** .5 for name, value in squared.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'Downloads/MOT17/train')
    parser.add_argument('--scene', default='MOT17-05-FRCNN')
    parser.add_argument('--frame', type=int, default=20)
    parser.add_argument('--gap', type=int, default=1)
    parser.add_argument('--size', type=int, default=320)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--output', type=Path, default=HERE / 'results/smoke_v1')
    args = parser.parse_args()
    assert args.steps > 0
    # Refuse to silently overwrite a completed experiment.
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    started = time.perf_counter()
    batch, metadata = load_pair(args.root, args.scene, args.frame, args.gap, args.size)
    model = SharedMotionModel().train()
    groups = model.parameter_groups()
    result = forward(model, batch)
    total, det, motion, components = model.losses(batch, result)
    audit = dict(detection_only=gradient_norms(det, groups),
                 motion_only=gradient_norms(motion, groups),
                 joint=gradient_norms(total, groups))
    for loss_name in ('detection_only', 'motion_only', 'joint'):
        for group_name in ('backbone', 'neck'):
            assert audit[loss_name][group_name] > 0
    assert audit['motion_only']['detection_head'] == 0
    assert audit['detection_only']['motion_head'] == 0
    assert audit['motion_only']['motion_head'] > 0
    assert audit['detection_only']['detection_head'] > 0
    # Each frame contributes to the learned motion path, not just geometry.
    images = batch['img'].clone().requires_grad_()
    output = model(images, batch['previous_boxes'], batch['dt_seconds'])
    image_grads = torch.autograd.grad(output['displacement'].square().sum(), images)[0]
    frame_gradient_norms = image_grads.flatten(1).norm(dim=1).tolist()
    assert all(x > 0 for x in frame_gradient_norms)
    # Negative control: frozen YOLO permits head training but no YOLO gradients.
    model.detector.requires_grad_(False)
    frozen = forward(model, batch)
    frozen_loss = torch.nn.functional.smooth_l1_loss(frozen['displacement'], batch['target_displacement'])
    frozen_audit = gradient_norms(frozen_loss, groups)
    assert frozen_audit['backbone'] == frozen_audit['neck'] == 0
    assert frozen_audit['motion_head'] > 0
    model.detector.requires_grad_(True)
    model.detector.model[-1].dfl.requires_grad_(False)
    # Save one trainable reference tensor per module group for update proof.
    references = {name: next(p for p in values if p.requires_grad) for name, values in groups.items()}
    before = {name: p.detach().clone() for name, p in references.items()}
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.detector.parameters() if p.requires_grad], 'lr': 1e-5},
        {'params': model.motion_head.parameters(), 'lr': 1e-4}], weight_decay=1e-4)
    history = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        output = forward(model, batch)
        total, det, motion, _ = model.losses(batch, output)
        assert torch.isfinite(total)
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        assert torch.isfinite(grad_norm)
        optimizer.step()
        row = dict(step=step + 1, joint_loss=total.item(), detection_loss=det.item(),
                   motion_loss=motion.item(), gradient_norm_before_clip=grad_norm.item())
        history.append(row)
        print(row, flush=True)
    with torch.no_grad():
        output = forward(model, batch)
        total, det, motion, _ = model.losses(batch, output)
        final = dict(joint_loss=total.item(), detection_loss=det.item(), motion_loss=motion.item())
        error_pixels = ((output['displacement'] - batch['target_displacement']) *
                        (batch['previous_boxes'][:, 2:] - batch['previous_boxes'][:, :2]) * args.size)
        endpoint_error = error_pixels.norm(dim=1).mean().item()
    changes = {name: (p.detach() - before[name]).abs().max().item() for name, p in references.items()}
    assert all(x > 0 for x in changes.values())
    checkpoint = args.output / 'prototype.pt'
    torch.save(dict(state_dict=model.state_dict(), metadata=metadata,
                    model_config=dict(motion_input='3x64x3x3 + geometry5', motion_output=2),
                    steps=args.steps, optimizer_state=optimizer.state_dict()), checkpoint)
    checks = dict(status='PASS', kind='single-pair real-image optimization smoke test only',
                  gradient_norms=audit, frozen_control=frozen_audit,
                  previous_current_image_gradient_norms=frame_gradient_norms,
                  reference_parameter_max_changes=changes,
                  trainable_parameters={n: sum(p.numel() for p in ps if p.requires_grad) for n, ps in groups.items()},
                  initial=history[0], final=final,
                  training_pair_endpoint_error_padded_pixels=endpoint_error,
                  held_out_evaluation=False, tracking_evaluation=False,
                  torch=torch.__version__, ultralytics=ultralytics.__version__,
                  seed=20261201, metadata=metadata,
                  checkpoint_sha256=digest(checkpoint),
                  code_sha256={p.name: digest(p) for p in HERE.glob('*.py')},
                  seconds=time.perf_counter() - started,
                  limitations=['Repeated one pair: lower training loss is not generalization.',
                               'Teacher-forced previous GT box; inference needs past predicted boxes.',
                               'No gradient through Kalman, NMS, or Hungarian.',
                               'Inter-frame displacement, not future forecasting or identity embedding.',
                               'MOT person-only labels; distractor/ignore-region training policy not finalized.'])
    (args.output / 'checks.json').write_text(json.dumps(checks, indent=2))
    with (args.output / 'losses.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print('PASS: gradient flow and real-image optimizer updates verified.', flush=True)
    print(args.output, flush=True)


if __name__ == '__main__':
    main()

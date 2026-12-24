import json
import time
import protocol as p
from network import AssociationNet, loss
import torch
import numpy as np


def validate(model, groups):
    model.eval()
    with torch.no_grad():
        return torch.cat([loss(model, groups[i:i + 16]) for i in range(0, len(groups), 16)]).mean().item()


def main():
    p.freeze()
    assert (p.OUT / 'test_checks.json').exists()
    torch.set_num_threads(4)
    groups = json.loads((p.OUT / 'groups.json').read_text())
    train = [g for g in groups if g['partition'] == 'train']
    validation = [g for g in groups if g['partition'] == 'validation']
    scaler = json.loads((p.OUT / 'scaler.json').read_text())
    positive = np.asarray([any(y == 1 for y in g['labels']) for g in train])
    weights = np.ones(len(train), np.float32)
    for flag in [True, False]:
        if (positive == flag).any():
            weights[positive == flag] = len(train) / (2 * int((positive == flag).sum()))
    for arm in p.ARMS:
        for seed in p.SEEDS:
            folder = p.OUT / 'models' / f'{arm}_s{seed}'
            if (folder / 'summary.json').exists():
                continue
            folder.mkdir(parents=True, exist_ok=False)
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = AssociationNet(arm, scaler)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
            initial = validate(model, validation)
            best, best_epoch, stale = initial, 0, 0
            def checkpoint(path, epoch):
                torch.save(dict(state_dict=model.state_dict(), kind=arm, epoch=epoch, seed=seed,
                                detector_sha256=p.digest(p.WARM)), path)
            checkpoint(folder / 'best.pt', 0)
            history = [dict(epoch=0, validation_loss=initial)]
            started = time.perf_counter()
            for epoch in range(1, p.MAX_EPOCHS + 1):
                model.train(); total, count = 0., 0
                order = torch.randperm(len(train), generator=generator).tolist()
                for start in range(0, len(order), 16):
                    ids = order[start:start + 16]
                    optimizer.zero_grad()
                    values = loss(model, [train[i] for i in ids])
                    objective = (values * torch.from_numpy(weights[ids])).mean()
                    assert torch.isfinite(objective)
                    objective.backward()
                    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.))
                    optimizer.step(); total += values.detach().sum().item(); count += len(ids)
                val = validate(model, validation)
                if val < best - 1e-5:
                    best, best_epoch, stale = val, epoch, 0
                    checkpoint(folder / 'best.pt', epoch)
                else:
                    stale += 1
                history.append(dict(epoch=epoch, train_loss=total / count, validation_loss=val))
                p.write(folder / 'epochs.csv', history)
                if epoch % 10 == 0:
                    print(arm, seed, epoch, 'val', val, 'best', best_epoch, flush=True)
                if stale >= p.PATIENCE:
                    break
            checkpoint(folder / 'final.pt', epoch)
            p.save(folder / 'summary.json', dict(arm=arm, seed=seed, epochs_run=epoch, selected_epoch=best_epoch,
                 initial_validation_loss=initial, best_validation_loss=best, final_validation_loss=val,
                 parameters=sum(v.numel() for v in model.parameters()),
                 best_sha256=p.digest(folder / 'best.pt'), final_sha256=p.digest(folder / 'final.pt'),
                 seconds=time.perf_counter() - started, frozen_detector_sha256=p.digest(p.WARM)))
            print(arm, seed, 'TRAIN COMPLETE', best_epoch, flush=True)


if __name__ == '__main__':
    main()

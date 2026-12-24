"""More training, three seeds, validation-selected epoch with zero baseline eligible."""
import json
import time
import settings as s
from residual_model import ResidualModel
import dataset
import torch


def validation(model, cached=None):
    model.eval()
    losses, zero_losses, squared, zero, n = [], [], 0., 0., 0
    with torch.no_grad():
        for record in dataset.records('validation'):
            if cached is None:
                b = dataset.load(record['path'])
                delta = model(b)['delta']
            else:
                b = cached[record['path']]
                delta = model.from_visual(b['visual'], b['context'])
            losses.append(model.residual_loss(delta, b['target']).item())
            zero_losses.append(model.residual_loss(torch.zeros_like(delta), b['target']).item())
            squared += (delta - b['target']).square().sum().item()
            zero += b['target'].square().sum().item()
            n += len(delta)
    model.train()
    return dict(validation_residual_loss=sum(losses) / len(losses),
                validation_zero_loss=sum(zero_losses) / len(zero_losses),
                normalized_endpoint_RMSE=(squared / n) ** .5,
                KF_zero_correction_RMSE=(zero / n) ** .5, objects=n)


def main():
    s.freeze()
    torch.set_num_threads(4)
    scaler = json.loads((s.OUT / 'scaler.json').read_text())
    first = ResidualModel(scaler['mean'], scaler['std']).eval()
    cached = dataset.cache_visual(first)
    del first
    for arm in s.ARMS:
        for seed in s.SEEDS:
            folder = s.OUT / 'models' / f'{arm}_s{seed}'
            if (folder / 'summary.json').exists():
                print(arm, seed, 'completed; retained', flush=True)
                continue
            folder.mkdir(parents=True, exist_ok=False)
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = ResidualModel(scaler['mean'], scaler['std']).train()
            frozen = arm == 'frozen_residual'
            if frozen:
                model.detector.requires_grad_(False)
            optimizer = torch.optim.AdamW([
                dict(params=[p for p in model.detector.parameters() if p.requires_grad], lr=1e-5),
                dict(params=model.head_parameters(), lr=1e-4)], weight_decay=1e-4)
            initial = validation(model, cached if frozen else None)
            assert abs(initial['validation_residual_loss'] - initial['validation_zero_loss']) < 1e-12
            best, best_epoch, best_stats = initial['validation_residual_loss'], 0, initial
            torch.save(dict(state_dict=model.state_dict(), epoch=0, arm=arm, seed=seed), folder / 'best.pt')
            history = [dict(epoch=0, **initial)]
            started = time.perf_counter()
            training = dataset.records('train')
            for epoch in range(1, s.EPOCHS + 1):
                total_loss, motion_loss = 0., 0.
                for count, i in enumerate(torch.randperm(len(training), generator=generator).tolist(), 1):
                    record = training[i]
                    optimizer.zero_grad(set_to_none=True)
                    if frozen:
                        b = cached[record['path']]
                        delta = model.from_visual(b['visual'], b['context'])
                        motion = model.residual_loss(delta, b['target'])
                        objective = 10 * motion
                    else:
                        b = dataset.load(record['path'])
                        result = model(b)
                        objective, _, motion = model.objective(b, result)
                    assert torch.isfinite(objective)
                    objective.backward()
                    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 10.)
                    assert torch.isfinite(norm)
                    optimizer.step()
                    total_loss += objective.item()
                    motion_loss += motion.item()
                    if not frozen and count % 80 == 0:
                        print(arm, seed, f'epoch{epoch}/{s.EPOCHS}', f'pair{count}/{len(training)}', flush=True)
                stats = validation(model, cached if frozen else None)
                if stats['validation_residual_loss'] < best - 1e-12:
                    best, best_epoch, best_stats = stats['validation_residual_loss'], epoch, stats
                    torch.save(dict(state_dict=model.state_dict(), epoch=epoch, arm=arm, seed=seed), folder / 'best.pt')
                row = dict(epoch=epoch, train_objective=total_loss / count,
                           train_residual_loss=motion_loss / count, **stats)
                history.append(row)
                s.write(folder / 'epochs.csv', history)
                print(arm, seed, row, 'best_epoch', best_epoch, flush=True)
            torch.save(dict(state_dict=model.state_dict(), epoch=s.EPOCHS, arm=arm, seed=seed), folder / 'final.pt')
            s.save(folder / 'summary.json', dict(arm=arm, seed=seed, epochs=s.EPOCHS,
                   optimizer_updates=s.EPOCHS * len(training), initial=initial, final=history[-1],
                   selected_epoch=best_epoch, selected_validation=best_stats,
                   zero_head_fallback=best_epoch == 0,
                   seconds=time.perf_counter() - started,
                   best_sha256=s.digest(folder / 'best.pt'), final_sha256=s.digest(folder / 'final.pt')))
            print(arm, seed, 'COMPLETE', flush=True)


if __name__ == '__main__':
    main()

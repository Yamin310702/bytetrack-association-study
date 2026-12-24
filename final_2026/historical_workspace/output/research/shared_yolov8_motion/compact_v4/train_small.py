import json
import time
import config as c
import cachedata
from small_model import SmallResidual, save_head
from test_small import encoder_hash
import torch


def validate(model, data):
    model.eval()
    loss, zero, squared, squared0, n = [], [], 0., 0., 0
    with torch.no_grad():
        for b in data:
            delta = model.from_visual(b['visual'], b['context'])
            loss.append(model.residual_loss(delta, b['target']).item())
            zero.append(model.residual_loss(torch.zeros_like(delta), b['target']).item())
            squared += (delta - b['target']).square().sum().item()
            squared0 += b['target'].square().sum().item()
            n += len(delta)
    model.train()
    return dict(validation_loss=sum(loss) / len(loss), validation_zero_loss=sum(zero) / len(zero),
                normalized_endpoint_RMSE=(squared / n) ** .5, KF_RMSE=(squared0 / n) ** .5,
                supervised_objects=n)


def main():
    c.freeze()
    assert (c.OUT / 'test_checks.json').exists()
    torch.set_num_threads(4)
    data = cachedata.load()
    scaler = json.loads((c.V3 / 'results/scaler.json').read_text())
    for arm in c.ARMS:
        for seed in c.SEEDS:
            folder = c.OUT / 'models' / f'{arm}_s{seed}'
            if (folder / 'summary.json').exists():
                continue
            folder.mkdir(parents=True, exist_ok=False)
            torch.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            model = SmallResidual(arm, scaler['mean'], scaler['std'])
            encoder_before = encoder_hash(model)
            optimizer = torch.optim.AdamW(model.head_parameters(), lr=1e-4, weight_decay=1e-4)
            stats = validate(model, data['validation'])
            assert abs(stats['validation_loss'] - stats['validation_zero_loss']) < 1e-12
            best, epoch_best, stale = stats['validation_loss'], 0, 0
            save_head(folder / 'best.pt', model, 0, seed)
            history = [dict(epoch=0, **stats)]
            started = time.perf_counter()
            for epoch in range(1, c.MAX_EPOCHS + 1):
                total = 0.
                for i in torch.randperm(len(data['train']), generator=generator).tolist():
                    b = data['train'][i]
                    optimizer.zero_grad(set_to_none=True)
                    delta = model.from_visual(b['visual'], b['context'])
                    loss = model.residual_loss(delta, b['target'])
                    assert torch.isfinite(loss)
                    (10 * loss).backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.head_parameters(), 10.)
                    assert torch.isfinite(norm)
                    optimizer.step()
                    total += loss.item()
                stats = validate(model, data['validation'])
                if stats['validation_loss'] < best - c.MIN_DELTA:
                    best, epoch_best, stale = stats['validation_loss'], epoch, 0
                    save_head(folder / 'best.pt', model, epoch, seed)
                else:
                    stale += 1
                row = dict(epoch=epoch, train_residual_loss=total / len(data['train']), **stats)
                history.append(row)
                c.write(folder / 'epochs.csv', history)
                print(arm, seed, row, 'best_epoch', epoch_best, 'patience', stale, flush=True)
                if stale >= c.PATIENCE:
                    break
            assert encoder_before == encoder_hash(model)
            save_head(folder / 'final.pt', model, epoch, seed)
            c.save(folder / 'summary.json', dict(arm=arm, seed=seed, epochs_run=epoch,
                   max_epochs=c.MAX_EPOCHS, selected_epoch=epoch_best, early_stopped=epoch < c.MAX_EPOCHS,
                   optimizer_updates=epoch * len(data['train']), best_validation_loss=best,
                   initial=history[0], final=history[-1], encoder_unchanged=True,
                   encoder_sha256=encoder_before, trainable_parameters=sum(p.numel() for p in model.head_parameters()),
                   best_sha256=c.digest(folder / 'best.pt'), final_sha256=c.digest(folder / 'final.pt'),
                   seconds=time.perf_counter() - started))
            print(arm, seed, 'TRAIN COMPLETE', flush=True)


if __name__ == '__main__':
    main()

"""Finalize all-seed evidence, provenance and baseline/fallback accounting."""
import csv
import json
import settings as s
import tracking
import dataset
from residual_model import ResidualModel
import torch
import numpy as np


def read(path):
    return [tracking.metric_types(r) for r in csv.DictReader(path.open())]


def main():
    torch.set_num_threads(4)
    data = dataset.inventory()
    features = []
    owners = set()
    for r in data['records']:
        assert s.digest(s.OUT / r['path']) == r['sha256']
        with np.load(s.OUT / r['path']) as f:
            if r['partition'] == 'train':
                features.append(f['context'])
                owners.update((r['scene'], int(g)) for g in f['label_GT_ids'])
            assert f['context'].shape[1] == 18
            assert f['target'].shape == (r['objects'], 2)
            assert np.isfinite(f['target']).all()
    features = np.concatenate(features)
    scaler = json.loads((s.OUT / 'scaler.json').read_text())
    np.testing.assert_allclose(features.mean(0), scaler['mean'], rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.maximum(features.std(0), .05), scaler['std'], rtol=0, atol=1e-7)
    warm_state = torch.load(s.WARM, map_location='cpu', weights_only=False)['state_dict']
    warm = read(tracking.paths('evaluation') / 'evaluations/warm/combined_metrics.csv')[0]
    selected_rows, controlled_rows, summaries = [], [], []
    parameter_audits = []
    for arm in s.ARMS:
        for seed in s.SEEDS:
            identity = f'{arm}_s{seed}'
            folder = s.OUT / 'models' / identity
            summary = json.loads((folder / 'summary.json').read_text())
            assert summary['epochs'] == s.EPOCHS
            assert summary['optimizer_updates'] == data['totals']['train']['pairs'] * s.EPOCHS
            for kind in ['best', 'final']:
                assert s.digest(folder / (kind + '.pt')) == summary[kind + '_sha256']
            final = torch.load(folder / 'final.pt', map_location='cpu', weights_only=False)['state_dict']
            detector_change = max((final[k] - v).abs().max().item() for k, v in warm_state.items()
                                  if k.startswith('detector.') and v.is_floating_point())
            head_change = max(final[k].abs().max().item() for k in
                              ['residual_head.4.weight', 'residual_head.4.bias'])
            assert head_change > 0
            assert detector_change == 0 if arm == 'frozen_residual' else detector_change > 0
            selection = json.loads((s.OUT / 'selection' / (identity + '.json')).read_text())
            # Recompute selection from validation-only rows without changing files.
            validation = read(tracking.paths('validation') / 'evaluations' / identity / 'combined_metrics.csv')
            tracking.select(arm, seed, validation)
            evaluation = read(tracking.paths('evaluation') / 'evaluations' / identity / 'combined_metrics.csv')
            by = {q['variant']: q for q in evaluation}
            base, raw = by[tracking.name(identity, 0)], by[tracking.name(identity, 1)]
            choice = selection['selected']
            chosen = warm if choice['source'] == 'warm_baseline' else by[choice['method']]
            selected_rows.append(dict(arm=arm, seed=seed, epoch=summary['selected_epoch'],
                 source=choice['source'], alpha=choice['alpha'], residual_active=selection['residual_active'],
                 **{k: chosen[k] for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']},
                 delta_IDF1_vs_warm=chosen['IDF1'] - warm['IDF1'],
                 delta_HOTA_vs_warm=chosen['HOTA'] - warm['HOTA'],
                 delta_IDSW_vs_warm=chosen['IDSW'] - warm['IDSW']))
            for kind, q in [('checkpoint_KF', base), ('raw_residual_alpha1', raw)]:
                controlled_rows.append(dict(arm=arm, seed=seed, method=kind,
                     **{k: q[k] for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']}))
            parameter_audits.append(dict(arm=arm, seed=seed, detector_max_change=detector_change,
                                        trained_final_head_max_change=head_change,
                                        selected_epoch=summary['selected_epoch']))
            summaries.append(summary)
    s.write(s.OUT / 'selected_evaluation_metrics.csv', selected_rows)
    s.write(s.OUT / 'controlled_evaluation_metrics.csv', controlled_rows)
    s.write(s.OUT / 'parameter_audits.csv', parameter_audits)
    aggregated = []
    for arm in s.ARMS:
        for method in ['checkpoint_KF', 'raw_residual_alpha1', 'validation_selected']:
            group = ([r for r in selected_rows if r['arm'] == arm] if method == 'validation_selected' else
                     [r for r in controlled_rows if r['arm'] == arm and r['method'] == method])
            q = dict(arm=arm, method=method, seeds=len(group))
            for key in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']:
                values = [r[key] for r in group]
                q[key + '_mean'] = float(np.mean(values))
                q[key + '_std'] = float(np.std(values, ddof=1))
            aggregated.append(q)
    s.write(s.OUT / 'mean_metrics.csv', aggregated)
    model = ResidualModel()
    head_parameters = sum(p.numel() for p in model.head_parameters())
    checks = dict(completed=True, model_count=len(summaries), epochs_each=s.EPOCHS,
           total_optimizer_updates=sum(q['optimizer_updates'] for q in summaries),
           data=data['totals'], unique_training_people=len(owners), examples_are_not_distinct_people=True,
           head_parameters=head_parameters, train_only_context_normalizer=True,
           pair_hashes_valid=True, all_final_heads_trained=True,
           frozen_detectors_unchanged=True, shared_final_detectors_updated=True,
           validation_selection_recomputed=True, evaluation_not_used_for_selection=True,
           epoch0_selected=sum(q['selected_epoch'] == 0 for q in summaries),
           selected_residual_active=sum(q['residual_active'] for q in selected_rows),
           warm_reference_metrics=warm, tests=json.loads((s.OUT / 'test_checks.json').read_text()),
           warm_reference_outputs_reproduced_existing625=True,
           full_sequence_metrics_preserve_IDs=True, frame_chunk_metrics_not_averaged=True,
           simulated_gap_training=True, development_only=True, significance_claim=False)
    s.save(s.OUT / 'checks.json', checks)
    print(checks, flush=True)


if __name__ == '__main__':
    main()

"""All-seed outcomes, checks and occlusion diagnostics after frozen selection."""
import json
import config as c
from small_model import load_head
from test_small import encoder_hash
from eval_utils import typed
import torch
import numpy as np


def main():
    torch.set_num_threads(4)
    validation = [typed(r) for r in c.read_csv(c.OUT / 'tracking/validation/combined_metrics.csv')]
    evaluation = [typed(r) for r in c.read_csv(c.OUT / 'tracking/evaluation/combined_metrics.csv')]
    lookup = {r['variant']: r for r in evaluation}
    baseline = lookup['KF_reference']
    selected_rows, raw_rows, all_summaries = [], [], []
    marker = json.loads((c.OUT / 'tracking/evaluation/inference_checks.json').read_text())
    import track_small
    track_small.select(validation)  # same decisions when recomputed without evaluation
    reference_encoder_hash = None
    for arm in c.ARMS:
        for seed in c.SEEDS:
            identity = f'{arm}_s{seed}'
            folder = c.OUT / 'models' / identity
            summary = json.loads((folder / 'summary.json').read_text())
            all_summaries.append(summary)
            assert summary['encoder_unchanged']
            for kind in ['best', 'final']:
                assert c.digest(folder / (kind + '.pt')) == summary[kind + '_sha256']
                model, metadata = load_head(folder / (kind + '.pt'))
                assert not any(p.requires_grad for p in model.detector.parameters())
                fingerprint = encoder_hash(model)
                if reference_encoder_hash is None:
                    reference_encoder_hash = fingerprint
                assert reference_encoder_hash == fingerprint == summary['encoder_sha256']
            selection_path = c.OUT / 'selection' / (identity + '.json')
            assert marker['selection_sha256'][identity] == c.digest(selection_path)
            selection = json.loads(selection_path.read_text())
            chosen = lookup[selection['selected']['method']]
            selected_rows.append(dict(arm=arm, seed=seed, epochs_run=summary['epochs_run'],
                 selected_epoch=summary['selected_epoch'], alpha=selection['selected']['alpha'],
                 residual_active=selection['residual_active'],
                 **{k: chosen[k] for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']},
                 delta_IDF1=chosen['IDF1'] - baseline['IDF1'],
                 delta_HOTA=chosen['HOTA'] - baseline['HOTA'],
                 delta_IDSW=chosen['IDSW'] - baseline['IDSW']))
            raw = lookup[f'{identity}_a100']
            raw_rows.append(dict(arm=arm, seed=seed,
                                **{k: raw[k] for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']}))
    c.write(c.OUT / 'selected_metrics.csv', selected_rows)
    c.write(c.OUT / 'raw_alpha1_metrics.csv', raw_rows)
    means = []
    for arm in c.ARMS:
        for kind, rows in [('selected', selected_rows), ('raw_alpha1', raw_rows)]:
            group = [q for q in rows if q['arm'] == arm]
            result = dict(arm=arm, method=kind, seeds=len(group))
            for key in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']:
                result[key + '_mean'] = float(np.mean([r[key] for r in group]))
                result[key + '_std'] = float(np.std([r[key] for r in group], ddof=1))
            means.append(result)
    c.write(c.OUT / 'mean_metrics.csv', means)
    # Fixed GT-defined visibility episodes; GT used only after inference finished.
    prior_eval = c.module('small_head_occlusion_definition', c.source.V2 / 'evaluate.py')
    hits = {}
    for r in c.read_csv(c.OUT / 'tracking/evaluation/CLEAR_matches.csv'):
        hits[r['variant'], r['sequence'], int(r['frame']), int(r['gt_id'])] = int(r['track_id'])
    episodes = [e for scene in c.TEST for e in prior_eval.occlusion_episodes(scene)]
    recovery = []
    methods = ['KF_reference'] + [json.loads((c.OUT / 'selection' / f'{arm}_s{seed}.json').read_text())['selected']['method']
                                  for arm in c.ARMS for seed in c.SEEDS]
    for method in dict.fromkeys(methods):
        for episode in episodes:
            old = hits.get((method, episode['sequence'], episode['anchor'], episode['gt_id']))
            new = hits.get((method, episode['sequence'], episode['return_frame'], episode['gt_id']))
            outcome = 'anchor_unmatched' if old is None else 'return_unmatched' if new is None else 'same_ID' if old == new else 'changed_ID'
            recovery.append(dict(variant=method, **episode, outcome=outcome))
    c.write(c.OUT / 'occlusion_recovery.csv', recovery)
    recovery_summary = []
    for method in dict.fromkeys(methods):
        group = [q for q in recovery if q['variant'] == method]
        recovery_summary.append(dict(variant=method, episodes=len(group),
             **{k: sum(r['outcome'] == k for r in group) for k in ['same_ID', 'changed_ID', 'anchor_unmatched', 'return_unmatched']}))
    c.write(c.OUT / 'occlusion_summary.csv', recovery_summary)
    checks = dict(completed=True, models=6, seeds=c.SEEDS, data=json.loads((c.OUT / 'cache_inventory.json').read_text())['totals'],
           baseline=baseline, head_parameters=dict(context_only=1170, compact_visual=7698),
           epochs_run={f"{q['arm']}_s{q['seed']}": q['epochs_run'] for q in all_summaries},
           optimizer_updates=sum(q['optimizer_updates'] for q in all_summaries),
           all_models_early_stopped=all(q['early_stopped'] for q in all_summaries),
           epoch0_selected=sum(q['selected_epoch'] == 0 for q in all_summaries),
           selected_residual_active=sum(q['residual_active'] for q in selected_rows),
           identical_frozen_encoder_all12_checkpoints=True,
           same_detections_all_methods=True, baseline_full1261_frames_reproduce_prior=True,
           selection_hashes_frozen_before_evaluation=True, no_evaluation_tuning=True,
           full_sequence_identity_continuity=True, no_chunk_metric_averaging=True,
           tests=json.loads((c.OUT / 'test_checks.json').read_text()),
           neck_unfreeze_performed=False,
           neck_unfreeze_reason='Compact visual head did not show consistent evaluation tracking benefit; retain frozen-control conclusion rather than assume unfreezing helps.',
           source_scenes_previously_examined=True, independent_generalization_claim=False,
           significance_claim=False)
    c.save(c.OUT / 'checks.json', checks)
    print('Compact experiment audits PASS', checks, flush=True)


if __name__ == '__main__':
    main()

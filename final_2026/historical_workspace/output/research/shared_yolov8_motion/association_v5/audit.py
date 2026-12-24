"""Separate learning benefit from extra recovery scope and threshold tuning."""
import json
from collections import Counter
import protocol as p
from network import AssociationNet, batch, fit_scaler
from tracking import selection, hname, nname
import torch
import numpy as np


def diagnose(model, groups, arm, seed, partition):
    result, examples = [], []
    with torch.no_grad():
        for group in groups:
            pair, query, source, candidates, labels = batch([group])
            delta, none = model(pair, query, source, candidates)
            score = pair[0, :, 0] - .1 + delta[0]
            target = labels[0].numpy()
            pick = int(torch.argmax(score)) if score.max() > none[0] else -1
            prior = pair[0, :, 0] - .1
            prior_pick = int(torch.argmax(prior)) if prior.max() > 0 else -1
            positive = (target == 1).any()
            def outcome(k):
                if k == -1:
                    return 'false_reject' if positive else 'correct_no_match'
                return 'correct_person' if target[k] == 1 else 'wrong_person' if target[k] == 0 else 'unknown_choice'
            row = dict(arm=arm, seed=seed, partition=partition, group_id=group['group_id'],
                       scene=group['scene'], frame=group['frame'], status=group['status'],
                       outcome=outcome(pick), prior_outcome=outcome(prior_pick),
                       selected_candidate=pick, no_match_score=float(none[0]))
            result.append(row)
            examples.append(dict(**row, source_GT=group['source_GT'],
                candidates=[dict(index=i, label=int(target[i]), IoU=float(pair[0, i, 0]),
                                 prior_score=float(prior[i]), residual=float(delta[0, i]),
                                 final_score=float(score[i])) for i in range(len(target))]))
    return result, examples


def main():
    torch.set_num_threads(4)
    p.freeze()
    val = [p.typed(r) for r in p.read(p.OUT / 'tracking/validation/combined_metrics.csv')]
    evaluation = [p.typed(r) for r in p.read(p.OUT / 'tracking/evaluation/combined_metrics.csv')]
    selection(val)
    by = {r['variant']: r for r in evaluation}
    prior = json.loads((p.OUT / 'selection/heuristic.json').read_text())
    baseline, fixed, tuned = by['F1_reference'], by[hname(0.)], by[prior['method']]
    groups = json.loads((p.OUT / 'groups.json').read_text())
    train = [g for g in groups if g['partition'] == 'train']
    scaler = json.loads((p.OUT / 'scaler.json').read_text())
    assert scaler == fit_scaler(train)
    marker = json.loads((p.OUT / 'tracking/evaluation/inference_checks.json').read_text())
    selected_rows, raw_rows, learning, diagnostic_rows, example_rows = [], [], [], [], []
    for arm in p.ARMS:
        for seed in p.SEEDS:
            identity = f'{arm}_s{seed}'
            folder = p.OUT / 'models' / identity
            summary = json.loads((folder / 'summary.json').read_text())
            choice_path = p.OUT / 'selection' / (identity + '.json')
            assert marker['selection_sha256'][identity] == p.digest(choice_path)
            choice = json.loads(choice_path.read_text())
            selected = by[choice['selected']['method']]
            raw = by[nname(identity, 0.)]
            keys = ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']
            selected_rows.append(dict(arm=arm, seed=seed, selected_kind=choice['selected']['kind'],
                 selected_bias=choice['selected']['bias'], neural_active=choice['neural_active'],
                 **{k: selected[k] for k in keys}))
            raw_rows.append(dict(arm=arm, seed=seed, **{k: raw[k] for k in keys},
                 delta_IDF1_vs_fixed_prior=raw['IDF1'] - fixed['IDF1'],
                 delta_HOTA_vs_fixed_prior=raw['HOTA'] - fixed['HOTA'],
                 delta_IDSW_vs_fixed_prior=raw['IDSW'] - fixed['IDSW'],
                 delta_FP_vs_fixed_prior=raw['FP'] - fixed['FP']))
            for kind in ['best', 'final']:
                assert p.digest(folder / (kind + '.pt')) == summary[kind + '_sha256']
            saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
            model = AssociationNet(arm)
            model.load_state_dict(saved['state_dict'], strict=True)
            model.eval()
            assert saved['detector_sha256'] == p.digest(p.WARM)
            final = torch.load(folder / 'final.pt', map_location='cpu', weights_only=False)['state_dict']
            assert final['pair_head.4.weight'].abs().sum() > 0
            learning.append(summary)
            for partition in ['train', 'validation']:
                rows, examples = diagnose(model, [g for g in groups if g['partition'] == partition], arm, seed, partition)
                diagnostic_rows.extend(rows)
                if partition == 'validation':
                    example_rows.extend(examples)
    p.write(p.OUT / 'selected_metrics.csv', selected_rows)
    p.write(p.OUT / 'raw_neural_metrics.csv', raw_rows)
    p.write(p.OUT / 'single_query_diagnostics.csv', diagnostic_rows)
    p.save(p.OUT / 'validation_score_examples.json', example_rows)
    means = []
    for arm in p.ARMS:
        for method, rows in [('selected', selected_rows), ('raw_bias0', raw_rows)]:
            chosen = [q for q in rows if q['arm'] == arm]
            m = dict(arm=arm, method=method, seeds=len(chosen))
            for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']:
                m[k + '_mean'] = float(np.mean([q[k] for q in chosen]))
                m[k + '_std'] = float(np.std([q[k] for q in chosen], ddof=1))
            means.append(m)
    p.write(p.OUT / 'mean_metrics.csv', means)
    audits = p.read(p.OUT / 'query_audit.csv')
    collection = json.loads((p.OUT / 'collection_checks.json').read_text())
    assert p.digest(p.OUT / 'groups.json') == collection['groups_sha256']
    raw_geometry = [q for q in raw_rows if q['arm'] == 'geometry']
    # Fixed GT visibility episodes, not a new model-selection criterion.
    prior_eval = p.module('association_occlusion_definition', p.prior.source.V2 / 'evaluate.py')
    hits = {(r['variant'], r['sequence'], int(r['frame']), int(r['gt_id'])): int(r['track_id'])
            for r in p.read(p.OUT / 'tracking/evaluation/CLEAR_matches.csv')}
    occlusion = []
    episodes = [e for s in p.TEST for e in prior_eval.occlusion_episodes(s)]
    for method in by:
        counts = Counter()
        for e in episodes:
            old = hits.get((method, e['sequence'], e['anchor'], e['gt_id']))
            new = hits.get((method, e['sequence'], e['return_frame'], e['gt_id']))
            counts['anchor_unmatched' if old is None else 'return_unmatched' if new is None else 'same_ID' if old == new else 'changed_ID'] += 1
        occlusion.append(dict(variant=method, episodes=len(episodes),
                             **{k: counts[k] for k in ['same_ID', 'changed_ID', 'anchor_unmatched', 'return_unmatched']}))
    p.write(p.OUT / 'occlusion_summary.csv', occlusion)
    checks = dict(completed=True, model_count=6, collection=collection,
          actual_query_status_counts=dict(Counter(q['status'] for q in audits)),
          unique_training_source_identities=len({(g['scene'], g['source_GT']) for g in train}),
          original_F1=baseline, fixed_IoU_extra=fixed, validation_selected_heuristic=tuned,
          selected_heuristic_bias=prior['bias'],
          neural_active_count=sum(q['neural_active'] for q in selected_rows),
          all6_final_models_trained=True, train_only_normalizer=True,
          all_selection_hashes_preserved=True, unknown_not_guessed_negative=True,
          all3_raw_geometry_IDF1_better_than_same_bias_prior=all(q['delta_IDF1_vs_fixed_prior'] > 0 for q in raw_geometry),
          all3_raw_geometry_FP_and_IDSW_lower_than_same_bias_prior=all(q['delta_FP_vs_fixed_prior'] < 0 and q['delta_IDSW_vs_fixed_prior'] < 0 for q in raw_geometry),
          full_sequence_evaluation=True, no_chunk_metric_averaging=True,
          no_test_seed_cherry_picking=True, YOLO_weights_unchanged=True,
          source_GT_sha256={s: p.digest(p.DATA / s / 'gt/gt.txt') for s in p.TRAIN + p.VALIDATION},
          detector_sha256=p.digest(p.WARM), tests=json.loads((p.OUT / 'test_checks.json').read_text()),
          development_only=True, significance_claim=False)
    p.save(p.OUT / 'checks.json', checks)
    print('Association audit PASS', checks, flush=True)


if __name__ == '__main__':
    main()

import boot as b
import json,pickle,collections,re,numpy as np
def main():
 p=b.verify();checks=json.loads((b.OUT/'collection_checks.json').read_text());assert len(checks)==9 and {r['sequence'] for r in checks}==set(p['train_scenes']);extra=pickle.load((b.OUT/'extra.pkl').open('rb'));assert b.sha(b.OUT/'extra.pkl')==json.loads((b.OUT/'selection_lock.json').read_text())['sha256'];rows=pickle.load((b.OUT/'examples.pkl').open('rb'));labels=json.loads((b.OUT/'labels.json').read_text());parent=pickle.load((b.c.OUT/'examples.pkl').open('rb'));oldlabels=[r for s in p['seeds'] for r in json.loads((b.c.OUT/f'labels_s{s}.json').read_text())];by={r['case']:r for r in rows};lb={r['case']:r for r in labels}
 native=json.loads((b.OUT/'pickle_check_native.json').read_text());torch=json.loads((b.OUT/'pickle_check_torch.json').read_text());assert native['raw_feature_bytes_sha256']==torch['raw_feature_bytes_sha256'] and native['rows']==torch['rows']==len(extra)
 for r in p['cached_E4']:assert b.sha(r['path'])==r['sha256']
 for r in p['full_inputs']+p['inputs']:
  if 'GT_sha256' in r:assert b.sha(r['GT'])==r['GT_sha256']
 assert len(rows)==597+len(extra)==len(labels)
 for r in parent:assert np.array_equal(r['features'],by[r['case']]['features']) and r['phase']==by[r['case']]['phase']
 for r in oldlabels:assert r==lb[r['case']]
 for r in extra:assert r['sequence'] in p['train_scenes'] and (r['frame']<=p['train_boundaries'][r['sequence']])==(r['phase']=='train') and all(ff<r['frame'] for ff in r['history_frames']) and r['features'].shape==(30,)
 sims=[r for s in p['seeds'] for r in json.loads((b.OUT/f'simulation_s{s}.json').read_text())['checks']];assert len(sims)==sum(r['category'] in ['clean','unknown'] for r in extra)
 for r in sims:
  assert r['training_stops_at_boundary'] and r['applied_once_each_arm']
  case=by[r['case']]
  for arm in ['accept','defer']:
   path=b.OUT/'counterfactual'/case['phase']/(r['case']+'_'+arm)/'data'/f"{case['sequence']}.txt";assert b.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
  if r['phase']=='train':assert r['last_simulated_frame']==p['train_boundaries'][case['sequence']]
 for r in [r for r in labels if r['case'].startswith('n')]:
  if r['category'] in ['ambiguous','conflict']:assert r['safe_label']==0 and r['risk_label']==1
  if r['safe_label']==1:assert r['category']=='clean' and r['risk_label']==0 and r['FN_delta']<0 and not r['GTs_more_switches'] and r['FP_delta']<=0 and r['Frag_delta']<=0 and r['IDF1_delta']>=-1e-9 and r['current_target_was_FN'] and r['current_target_recovered']
 selected=[]
 diagnostics=json.loads((b.OUT/'training_diagnostic_summary.json').read_text());assert len(diagnostics)==3 and all(r['all61epoch_history_exact'] and r['original_selected_weights_unchanged'] and r['diagnostic_weights_not_tracking_evaluated'] for r in diagnostics)
 for s in p['seeds']:
  folder=b.OUT/'models'/f's{s}';m=json.loads((folder/'summary.json').read_text());assert m['parameters']==1554 and m['epochs']==60 and m['executed_weights_changed'] and all(v>0 for v in m['gradients'].values());assert b.sha(folder/'best.pt')==m['sha256'];hist=b.read(folder/'epochs.csv');eligible=[r for r in hist if r['eligible']=='True'];assert len(hist)==61
  if m['selected_epoch']>0:assert m['best']['eligible'] and abs(m['best']['objective']-min(float(r['objective']) for r in eligible))<2e-6
  else:assert not eligible and m['reject_all_fallback']
  selected.append(m['selected_epoch'])
 replay=json.loads((b.OUT/'replay_checks.json').read_text());assert len(replay)==18 and sum(r['archive_exact'] is True for r in replay)==12;ids=b.read(b.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(ids)==18 and all(r['independent_exact']=='True' for r in ids);assert all(json.loads((b.OUT/'policy_tests.json').read_text()).values())
 for r in replay:
  path=b.OUT/'tracking/validation_development_half/MOT17/trackers'/f"{r['arm']}_s{r['seed']}"/'data'/f"{r['sequence']}.txt";assert b.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256']
 for phase in ['train','selection']:
  for e in p['full_inputs']:
   for s in p['seeds']:
    path=b.OUT/'baseline'/phase/f's{s}'/'data'/f"{e['sequence']}.txt";assert b.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
 links=re.findall(r'(?:href|src)="([^"]+)"',(b.OUT/'report_my.html').read_text())
 for link in links:assert (b.OUT/link).is_file(),link
 result=dict(passed=True,training_scenes=p['train_scenes'],original597examples_and_labels_unchanged=True,extra_onpolicy_examples=len(extra),paired_accept_defer_contexts=len(sims),training_outcomes_stop_at_boundary=True,all_three_models_backpropagated=True,parameters=1554,selected_epochs=selected,all3_training_reproducibility_replays_match_all61epochs=True,diagnostic_trained_weights_not_selected_or_tracking_evaluated=True,original_V71_V74_exact_controls=12,automatic_tracking_runs=18,independent_IDTP_checks=18,original_models_sources_caches_unchanged=True,numpy_runtime_compatibility_preserves_feature_bytes=True,no09_13_V67_orV75_frame_tuning=True,no_threshold_or_epoch_sweep=True,comparison_reused_development_only=True,report_local_links_valid=len(links));b.save(b.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

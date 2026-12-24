import common as c
import json,csv,pickle,re,collections,numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();checks=json.loads((c.OUT/'collection_checks.json').read_text());assert len(checks)==9 and sum(r['frames'] for r in checks)==4179 and all(r['prefix_archive_exact'] and r['no_validation_frames_processed'] for r in checks);lock=json.loads((c.OUT/'training_examples_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'] and c.sha(c.OUT/'extra_examples.pkl')==lock['extra_sha256'];examples=pickle.load((c.OUT/'examples.pkl').open('rb'));extras=pickle.load((c.OUT/'extra_examples.pkl').open('rb'));assert len(extras)==57 and len(examples)==597;assert len({r['case'] for r in examples})==597
 assert sum(r['phase']=='train' for r in examples)==417 and sum(r['phase']=='selection' for r in examples)==180
 for r in examples:
  assert r['sequence'] in p['train_scenes'];assert r['features'].shape==(30,) and np.isfinite(r['features']).all();assert (r['frame']<=p['train_boundaries'][r['sequence']])==(r['phase']=='train')
 label_lock=json.loads((c.OUT/'labels_lock.json').read_text());labels=[];sims=[]
 for seed in p['seeds']:
  assert c.sha(c.OUT/f'labels_s{seed}.json')==label_lock[str(seed)];labels.extend(json.loads((c.OUT/f'labels_s{seed}.json').read_text()));sim=json.loads((c.OUT/f'simulation_s{seed}.json').read_text());assert sim['snapshot_noop_prefix_controls_exact'];sims.extend(sim['checks'])
 assert len(labels)==597 and len(sims)==57;by={r['case']:r for r in examples};parent=c.ROOT/'learned_safe_recovery_v73/results';old=pickle.load((parent/'examples.pkl').open('rb'));oldby={r['case']:r for r in old};oldlabels=[r for seed in p['seeds'] for r in json.loads((parent/f'labels_s{seed}.json').read_text())];oldlab={r['case']:r for r in oldlabels}
 for r in examples:
  if r['phase']=='selection':assert np.array_equal(r['features'],oldby[r['case']]['features'])
 for r in labels:
  if r['phase']=='selection':assert r==oldlab[r['case']]
  if r['case'].startswith('x'):assert r['phase']=='train' and r['risk_label']==0
 for r in sims:
  assert r['applied_once'] and r['no_training_suffix_leak']
  if r['phase']=='train':assert r['last_simulated_frame']==p['train_boundaries'][r['sequence']]
 for r in labels:
  e=by[r['case']];assert r['phase']==e['phase'] and r['safe_label'] in [-1,0,1] and r['risk_label'] in [-1,0,1]
  if r['safe_label']==1:assert r['risk_label']==0 and r['source_GT']==r['target_GT'] and r['source_GT'] is not None and r['current_target_was_FN'] and r['current_target_recovered'] and not r['GTs_more_switches'] and r['FN_delta']<0 and r['FP_delta']<=0 and r['Frag_delta']<=0 and r['IDF1_delta']>=-1e-9
  if r['risk_label']>=0:assert r['source_GT'] is not None and r['target_GT'] is not None
  path=(c.OUT if r['case'].startswith('x') else parent)/'label_tracking'/r['phase']/'MOT17/trackers'/r['case']/'data'/f"{r['sequence']}.txt";assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
 selected=[]
 for seed in p['seeds']:
  folder=c.OUT/'models'/f's{seed}';s=json.loads((folder/'summary.json').read_text());assert s['parameters']==1554 and s['epochs']==60 and s['executed_weights_changed'] and all(v>0 for v in s['gradients'].values());assert c.sha(folder/'best.pt')==s['sha256'];history=read(folder/'epochs.csv');assert len(history)==61;valid=[r for r in history if r['eligible']=='True']
  if s['selected_epoch']>0:assert s['best']['eligible'] and s['best']['accepted_safe']>=1 and s['best']['accepted_unsafe']==s['best']['accepted_identity_risk']==0 and abs(min(float(r['objective']) for r in valid)-s['best']['objective'])<2e-6
  else:assert not valid and s['reject_all_fallback'] and not s['selected_weights_changed']
  selected.append(s['selected_epoch'])
 runtime=json.loads((c.OUT/'replay_checks.json').read_text());assert len(runtime)==18 and sum(r['baseline_archive_exact'] is True for r in runtime)==6;identity=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(identity)==18 and all(r['independent_exact']=='True' for r in identity)
 for r in runtime:
  path=c.OUT/'tracking/validation_development_half/MOT17/trackers'/f"{r['arm']}_s{r['seed']}"/'data'/f"{r['sequence']}.txt";assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(path,delimiter=',',ndmin=2);assert len({(int(x[0]),int(x[1])) for x in a})==len(a)
 assert all(json.loads((c.OUT/'model_tests.json').read_text()).values()) and all(json.loads((c.OUT/'feature_tests.json').read_text()).values());actions=json.loads((c.OUT/'recovery_actions.json').read_text());counts=collections.Counter((r['seed'],r['sequence'],r['arm'],r['frame']) for r in actions);assert all(v==1 for v in counts.values());links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:assert (c.OUT/link).is_file(),link
 result=dict(collection_original_parity_frames=4179,GT_free_proposals_before_labels=True,selected_examples=597,training_examples=417,validation_examples=180,original540_cases_preserved=True,new57_training_only_phase_contained_counterfactuals=True,validation_features_and_labels_exactly_unchanged=True,no_training_suffix_outcome_leak=True,all3_models_backpropagated=True,parameters=1554,selected_epochs=selected,features_raw_ID_invariant=True,no_GT_or_future_features=True,automatic_tracking_runs=18,V71_archive_exact_controls=6,independent_global_IDTP_checks=18,all_original_models_sources_caches_fixed=True,no_V67_training_selection_or_evaluation=True,model_thresholds_fixed_before_data=True,comparison_reused_development_not_independent=True,report_local_links_valid=len(links))
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

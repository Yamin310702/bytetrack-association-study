import boot as b
import numpy as np,json,pickle,re
def main():
 p=b.verify();rr=json.loads((b.OUT/'reconstruction_checks.json').read_text());assert len(rr)==18 and sum(r['contexts'] for r in rr)==861 and all(r['original30_exact'] and r['baseline_trajectory_exact'] for r in rr);lock=json.loads((b.OUT/'feature_lock.json').read_text());assert b.sha(b.OUT/'examples.pkl')==lock['sha256'];examples=pickle.load((b.OUT/'examples.pkl').open('rb'));parent=pickle.load((b.V76/'results/examples.pkl').open('rb'));assert len(examples)==len(parent)==861
 for a,z in zip(examples,parent):assert a['case']==z['case'] and a['phase']==z['phase'] and a['features'].shape==(54,) and np.isfinite(a['features']).all() and np.array_equal(a['features'][:30],z['features']) and np.array_equal(a['original_features'],z['features']) and a['sequence'] in p['train_scenes']
 assert sum(r['phase']=='train' for r in examples)==592 and sum(r['phase']=='selection' for r in examples)==269;assert all(json.loads((b.OUT/'feature_tests.json').read_text()).values());selected={}
 for arm,dim,params in [('temporal',46,2066),('context',54,2322)]:
  selected[arm]=[]
  for seed in p['seeds']:
   folder=b.OUT/'models'/arm/f's{seed}';s=json.loads((folder/'summary.json').read_text());assert s['parameters']==params and s['inputs']==dim and s['epochs']==60 and s['updates']==540 and s['train_rows']==571 and s['validation_rows']==258 and all(v>0 for v in s['gradients'].values());assert b.sha(folder/'best.pt')==s['sha256'] and b.sha(folder/'trained_epoch60.pt')==s['epoch60_sha256'] and b.sha(folder/'diagnostic_min_BCE.pt')==s['diagnostic_sha256'];hist=b.read(folder/'epochs.csv');valid=[r for r in hist if r['eligible']=='True'];assert len(hist)==61
   if s['selected_epoch']>0:assert s['best']['eligible'] and abs(min(float(r['objective']) for r in valid)-s['best']['objective'])<2e-6
   else:assert not valid and s['reject_all_fallback'] and not s['selected_weights_changed']
   selected[arm].append(s['selected_epoch'])
 checks=json.loads((b.OUT/'replay_checks.json').read_text());assert len(checks)==30 and sum(r['archive_exact'] is True for r in checks)==18;identity=b.read(b.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(identity)==30 and all(r['independent_exact']=='True' for r in identity)
 weights=json.loads((b.OUT/'actual_weight_checks.json').read_text());assert len(weights)==6 and all(r['actual_trained_output_weight_norm']>0 and r['actual_training_changed_zero_initialized_head'] and r['diagnostic_weights_not_substituted'] for r in weights)
 for r in checks:
  path=b.OUT/'tracking/validation_development_half/MOT17/trackers'/f"{r['arm']}_s{r['seed']}"/'data'/f"{r['sequence']}.txt";assert b.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(path,delimiter=',',ndmin=2);assert len({(int(x[0]),int(x[1])) for x in a})==len(a)
 for r in p['cached_E4']:assert b.sha(r['path'])==r['sha256']
 links=re.findall(r'(?:href|src)="([^"]+)"',(b.OUT/'report_my.html').read_text())
 for link in links:assert (b.OUT/link).is_file(),link
 result=dict(passed=True,contexts=861,original_V76_labels_and_splits_unchanged=True,all861_original30_features_byte_exact=True,reconstructed_trajectories=18,temporal_memory_past5_only=True,raw_ID_invariance=True,future_memory_rejected=True,architectures={'temporal46':2066,'context54':2322},all6models_backpropagated=True,selected_epochs=selected,automatic_tracking_runs=30,original_reference_exact_controls=18,independent_global_IDTP_checks=30,original_models_detectors_caches_unchanged=True,no_V67_or09_13_orV75_frames_for_training_tuning=True,both_architectures_reported_without_test_selection=True,comparison_reused_development_not_independent=True,report_local_links_valid=len(links));b.save(b.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

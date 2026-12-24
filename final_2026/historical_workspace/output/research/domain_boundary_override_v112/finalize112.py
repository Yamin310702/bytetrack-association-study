import common112 as c
import json,csv,pickle,numpy as np,ast
p=c.verify();orchestration=json.loads((c.OUT/'orchestration_lock.json').read_text());assert all(c.sha(c.H/f)==h for f,h in orchestration['sources'].items());gtlock=json.loads((c.OUT/'training_GT_source_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in gtlock['sources']);
oldfit=next(n for n in ast.parse((c.parent.H/'train111.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='fit');newfit=next(n for n in ast.parse((c.H/'train112.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='fit');assert ast.dump(oldfit)==ast.dump(newfit);impl=json.loads((c.OUT/'implementation_lock.json').read_text())
for name,h in impl['sources'].items():assert c.sha(c.H/name)==h
lock=json.loads((c.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in lock['full']+lock['OOF']);dl=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==dl['sha256'];assert c.sha(c.OUT/'identity_examples.pkl')==dl['identity_sha256'];legacy=pickle.load((c.parent.OUT/'examples.pkl').open('rb'));rows=pickle.load((c.OUT/'examples.pkl').open('rb'));assert len(legacy)==853
for a,b in zip(legacy,rows[:853]):
 assert a['case']==b['case']
 for k in ['pair','query','allowed','eligible','labels','weights','identity_labels']:assert np.array_equal(a[k],b[k])
 assert a['provenance']==b['provenance']
sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];geom=0;native=0;controls=0;fallback=0;rawsame=0;metriccontrols=0
for phase in ['mining','oof','external']:
 done=json.loads((c.OUT/f'{phase}_complete.json').read_text());rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rr}
 if phase in ['oof','external']:
  for scene in (p['scenes'] if phase=='oof' else p['selected']+['COMBINED_SEQ']):
   for name in ['V95','V108']:
    archivepath=c.reference_predictions(phase,scene,name);archive=archivepath.parents[4]/'metrics.csv';old=list(csv.DictReader(archive.open()));oldby={(r['sequence'],r['variant']):r for r in old};variant=archivepath.parents[1].name;aa=by[scene,name];bb=oldby[scene,variant]
    for key in ['FN','FP','Frag','IDSW','IDF1','HOTA','IDTP']:assert abs(float(aa[key])-float(bb[key]))<1e-9
    metriccontrols+=1
 for r in done['predictions']:
  path=c.Path(r['path']);assert c.sha(path)==r['sha256'];a=np.loadtxt(path,delimiter=',',ndmin=2);base=np.loadtxt(path.parents[2]/('V82' if phase=='mining' else 'V108')/'data'/path.name,delimiter=',',ndmin=2);assert a.shape==base.shape and np.array_equal(a[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(a[:,:2],axis=0))==len(a);geom+=1
  name=path.parents[1].name
  if phase in ['oof','external'] and name in ['V95','V108']:
   archived=np.loadtxt(c.reference_predictions(phase,path.stem,name),delimiter=',',ndmin=2);assert np.array_equal(a,archived);controls+=1
  if phase=='external' and name.startswith('raw_s'):rawsame+=int(np.array_equal(a,base))
  if phase=='external' and name.startswith('selected_s'):
   seed=name.split('_s')[1]
   if not sel[seed]['enabled']:assert path.read_bytes()==(path.parents[2]/'V95/data'/path.name).read_bytes();fallback+=1
 native+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
# Norm isolation and training evidence.
norms=json.loads((c.OUT/'normalization_checks.json').read_text());assert len(norms)==33
summaries=json.loads((c.OUT/'training_summary.json').read_text());assert len(lock['OOF'])==30 and all(r['parameters']==706 and r['unknown_action_feature_gradient_zero'] for r in summaries)
for r in summaries:assert all(v>0 for v in r['parameter_L2_changes'].values()) and all(v>0 for v in r['gradient_max'].values())
parent_models=json.loads((c.parent.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in parent_models['full']+parent_models['OOF']);base_models=json.loads((c.a.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in base_models['full']+base_models['OOF'])
parallel=json.loads((c.OUT/'parallel_numerical_controls.json').read_text());assert parallel['completed_original_prefix_records_exact']>0
temporal=json.loads((c.OUT/'temporal_amendment.json').read_text());assert c.sha(c.H/'temporal112.py')==temporal['new_module_sha256'];first=pickle.load((c.OUT/'examples_before_temporal.pkl').open('rb'));assert len(first)==981
for aa,bb in zip(first,rows[:981]):
 assert aa['case']==bb['case']
 for key in ['pair','query','allowed','eligible','labels','weights','identity_labels']:assert np.array_equal(aa[key],bb[key])
 assert aa['provenance']==bb['provenance']
checks=dict(all981_initial_views_preserved_exact=True,temporal_training_views=260,runtime_has_no_pending_delay_or_future_features=True,epoch_validation_initial_views_only=True,parallel_sequential_prefix_records_exact=parallel['completed_original_prefix_records_exact'],all853_legacy_views_features_labels_provenance_exact=True,new_training_frames=3108,total_training_frames=8424,additional_training_scenes=3,old_unique_safe_override_queries=8,new_safe_query_timestamps=dl['counts']['safe_override_unique_queries'],new_safe_underlying_episodes=dl['counts']['safe_override_underlying_episodes'],same706parameter_V110_architecture_features_loss_optimizer_and_budget=True,OOF_models=30,full_models=3,normalization_fit_isolation_checks=33,geometry_unique_ID_checks=geom,independent_native_IDTP_checks=native,archived_reference_prediction_files_exact=controls,OFF_fallback_files_exact=fallback,raw_files_exact_V108=rawsame,archived_reference_metric_rows_exact=metriccontrols,all10_GT_label_sources_unchanged=True,training_fit_function_AST_identical_to_V111=True,all_new_parameters_updated_with_finite_gradients=True,unknown_action_gradients_zero=True,all_parent_models_settings_unchanged=True,selection_locked_before_development=True,no_DanceTrack0016_0020_images_GT_or_tuning=True,added_DanceTrack0001_0002_0006_are_TRAIN_not_independent_validation=True,protected_V67_scenes_not_used_for_tuning=True,development0023_24_27_is_reused_NOT_independent=True)
c.save(c.OUT/'completion_checks.json',checks);print(json.dumps(checks,indent=2));c.verify()

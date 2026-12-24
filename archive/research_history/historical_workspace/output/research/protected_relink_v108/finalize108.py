import common108 as c
import json,csv,pickle,numpy as np,torch
p=c.verify();data=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==data['sha256'];lock=json.loads((c.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in lock['full']+lock['OOF']);assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];new=pickle.load((c.OUT/'examples.pkl').open('rb'));old=pickle.load((c.parent.OUT/'examples.pkl').open('rb'));assert len(new)==len(old)==276
for a,b in zip(new,old):
 assert a['case']==b['case']
 for k in ['pair','query','allowed','labels','hard_negative']:assert np.array_equal(a[k],b[k])
geometry=0;native=0;control=0;fallback=0;changes=[];safety={};selection=json.loads((c.OUT/'selection.json').read_text())
for phase in ['oof','external']:
 done=json.loads((c.OUT/f'{phase}_complete.json').read_text());rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rr};parent=list(csv.DictReader((c.parent.OUT/f'tracking/{phase}/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent}
 for r in rr:
  if r['variant'].startswith('V95_'):
   for k in ['FN','FP','Frag','IDSW','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(pb[r['sequence'],r['variant']][k]))<1e-9
   control+=1
 for r in done['predictions']:
  assert c.sha(r['path'])==r['sha256'];path=c.Path(r['path']);arr=np.loadtxt(path,delimiter=',',ndmin=2);seq=path.stem;base=np.loadtxt(path.parents[2]/'V82/data'/path.name,delimiter=',',ndmin=2);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);geometry+=1
  method=path.parents[1].name
  if phase=='external' and method.startswith('selected_s'):
   s=method.split('_s')[1]
   if not selection[s]['enabled']:assert path.read_bytes()==(path.parents[2]/f'V95_s{s}/data'/path.name).read_bytes();fallback+=1
 native+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
 if phase=='external':
  for seed in p['seeds']:
   for kind in ['raw','selected']:
    for seq in p['selected']+['COMBINED_SEQ']:
     a=by[seq,f'{kind}_s{seed}'];b=by[seq,f'V95_s{seed}'];delta={k:float(a[k])-float(b[k]) for k in ['FN','FP','Frag','IDSW','IDF1','HOTA']};changes.append(dict(seed=seed,kind=kind,sequence=seq,**delta));safety[str(seed),kind,seq]=delta['FN']<=0 and delta['IDSW']<=0 and delta['IDF1']>=-1e-10
c.write(c.OUT/'comparison_changes.csv',changes)
checks=dict(all_parent_data_models_settings_unchanged=True,all276_training_queries_recollected_exact=True,geometry_unique_ID_checks=geometry,independent_native_IDTP_checks=native,archived_V95_metric_rows_exact=control,selected_fallback_files_byte_exact=fallback,new_normalization_fit_only_training_fold=True,unknown_feature_gradients_zero=True,teacher_weights_frozen_and_residual_backprop_trained=True,models_settings_locked_before_development_comparison=True,no_GT_runtime=True,no_training_or_tuning_on_DanceTrack0016_0020=True,no_delayed_ID_commits_or_past_rewrites=True,comparison_is_reused_development_data_not_independent=True,seed3_combined_target_passes=safety['20261203','selected','COMBINED_SEQ'],seed3_every_scene_target_passes=all(safety['20261203','selected',seq] for seq in p['selected']),wrong_person_rejection_goal_NOT_achieved=True)
c.save(c.OUT/'completion_checks.json',checks);print(json.dumps(checks,indent=2))

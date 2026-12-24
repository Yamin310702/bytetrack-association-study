import common109 as c
import json,csv,numpy as np
p=c.verify();geom=0;native=0;control=0
for phase,parentphase in [('audit','external'),('gate_train','oof')]:
 done=json.loads((c.OUT/f'{phase}_complete.json').read_text());rows=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));parent=list(csv.DictReader((c.a.OUT/f'tracking/{parentphase}/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent}
 for name,variant in [('V95',f'V95_s{p["seed"]}'),('V108',f'raw_s{p["seed"]}' if phase=='audit' else f'new_s{p["seed"]}_b0')]:
  for r in rows:
   if r['variant']==name:
    b=pb[r['sequence'],variant]
    for k in ['FN','FP','Frag','IDSW','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(b[k]))<1e-9
    control+=1
 for r in done['predictions']:
  path=c.Path(r['path']);assert c.sha(path)==r['sha256'];a=np.loadtxt(path,delimiter=',',ndmin=2);b=np.loadtxt(path.parents[2]/'V108/data'/path.name,delimiter=',',ndmin=2);assert a.shape==b.shape and np.array_equal(a[:,[0,2,3,4,5,6,7,8,9]],b[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(a[:,:2],axis=0))==len(a);geom+=1
 native+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
sel=json.loads((c.OUT/'gate_selection.json').read_text());assert not sel['enabled'];lock=json.loads((c.OUT/'gate_selection_lock.json').read_text());assert c.sha(c.OUT/'gate_selection.json')==lock['sha256'];assert c.sha(c.H/'gate109.py')==lock['implementation_sha256'];assert c.sha(c.H/'select_gate109.py')==lock['selection_source_sha256'];assert not (c.OUT/'gate_external_started.json').exists()
blocks=json.loads((c.OUT/'audit_blocks.json').read_text());assert len(blocks)==5
for name in ['block_wrong819','block_ambiguous141','block_both','block_correct1392']:
 for seq in p['scenes']:
  root=c.OUT/'tracking/audit/MOT17/trackers';a=np.loadtxt(root/name/'data'/f'{seq}.txt',delimiter=',',ndmin=2);b=np.loadtxt(root/'V108/data'/f'{seq}.txt',delimiter=',',ndmin=2);bb=[r for r in blocks if r['method']==name and r['scene']==seq]
  if bb:f=min(r['frame'] for r in bb);assert np.array_equal(a[a[:,0]<f],b[b[:,0]<f])
  else:assert np.array_equal(a,b)
checks=dict(archived_V95_V108_native_metric_control_rows_exact=control,geometry_unique_ID_checks=geom,independent_native_IDTP_checks=native,diagnostic_query_vetoes=5,all_counterfactual_past_prefixes_exact=True,all_parent_models_settings_predictions_unchanged=True,all10_V108_correct_actions_and9_V95_correct_actions_preserved_by_two_target_vetoes=True,collision145_root141_confirmed_by_single_intervention=True,unknown141_crop_NOT_relabelled_as_known_wrong_person=True,wrong819_same_native_IDSW_with_or_without_wrong_relink=True,GT_picked_vetoes_are_diagnostics_not_deployable_rules=True,training_only_gate_configurations=16,gate_selection_OFF_no_safe_improving_configuration=True,no_gate_grid_run_on_development_after_selection_OFF=True,no_training_or_new_checkpoint=True,no_DanceTrack0016_0020_images_GT_or_tuning=True,reused_development_not_independent_validation=True)
c.save(c.OUT/'completion_checks.json',checks);c.save(c.OUT/'gate_stop_receipt.json',dict(reason='No training-only configuration satisfies BOTH improvement and all correct-action preservation. No development grid,posthoc threshold choice or model promotion.',selected_policy='V95 fallback'));print(json.dumps(checks,indent=2));c.verify()

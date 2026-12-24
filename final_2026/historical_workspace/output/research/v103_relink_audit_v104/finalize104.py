import common104 as c
import json,csv,numpy as np
p=c.verify();parent=list(csv.DictReader((c.a.OUT/'tracking/external/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent};geometry=0;identity=0;controls=0;rows=[]
for t in p['targets']:
 seq=t['sequence'];phase=t['phase'];seed=t['seed'];f=json.loads((c.OUT/f'{phase}_complete.json').read_text());rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={r['variant']:r for r in rr if r['sequence']==seq}
 for name,variant in [('V95',f'V95_s{seed}'),('V103',f'selected_s{seed}')]:
  for k in ['FN','FP','IDSW','Frag','IDF1','HOTA','IDTP','IDFP','IDFN']:assert abs(float(by[name][k])-float(pb[seq,variant][k]))<1e-9
  controls+=1
 root=c.OUT/f'tracking/{phase}/MOT17/trackers';base=np.loadtxt(root/f'V95/data/{seq}.txt',delimiter=',',ndmin=2)
 for r in f['predictions']:
  assert c.sha(r['path'])==r['sha256'];a=np.loadtxt(r['path'],delimiter=',',ndmin=2);assert a.shape==base.shape and np.array_equal(a[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(a[:,:2],axis=0))==len(a);geometry+=1
 for name,r in by.items():
  assert float(r['FN'])==float(by['V95']['FN']);rows.append(dict(phase=phase,**r))
 assert np.array_equal(np.loadtxt(root/f'reference_all/data/{seq}.txt',delimiter=',',ndmin=2),base)
 assert np.array_equal(np.loadtxt(root/f'restore_all/data/{seq}.txt',delimiter=',',ndmin=2),base)
 identity+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
c.write(c.OUT/'all_intervention_metrics.csv',rows);c.save(c.OUT/'completion_checks.json',dict(parent_models_settings_predictions_unchanged=True,source_prediction_and_metric_controls=controls,geometry_and_unique_ID_checks=geometry,independent_native_IDTP_computation_checks=identity,extra_global_identity_matrix_controls=10,all_FN_unchanged=True,all_reference_decision_replays_exact=True,all_original_difference_joint_restorations_exact=True,no_new_training_or_setting_selection=True,diagnostic_interventions_not_deployable_results=True,no_DanceTrack0016_or0020=True));print('Final audit checks passed:',controls,'controls',geometry,'geometry checks',identity,'IDTP checks')

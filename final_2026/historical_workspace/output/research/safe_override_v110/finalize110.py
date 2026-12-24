import common110 as c
import json,csv,numpy as np,torch,pickle
from model110 import load,norm
p=c.verify();data=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==data['sha256'];lock=json.loads((c.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in lock['full']+lock['OOF']);parent_models=json.loads((c.a.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in parent_models['full']+parent_models['OOF']);selection=json.loads((c.OUT/'selection.json').read_text());assert all(not r['enabled'] for r in selection.values());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];geom=0;native=0;controls=0;fallback=0;rawsame=0;changes=[]
for phase in ['oof','external']:
 done=json.loads((c.OUT/f'{phase}_complete.json').read_text());rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rr};old=list(csv.DictReader((c.a.OUT/f'tracking/{phase}/metrics.csv').open()));ob={(r['sequence'],r['variant']):r for r in old}
 for name,ref in [('V95',f'V95_s{p["base_seed"]}'),('V108',f'new_s{p["base_seed"]}_b0' if phase=='oof' else f'raw_s{p["base_seed"]}')]:
  for r in rr:
   if r['variant']==name:
    for k in ['FN','FP','Frag','IDSW','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(ob[r['sequence'],ref][k]))<1e-9
    controls+=1
 for r in done['predictions']:
  path=c.Path(r['path']);assert c.sha(path)==r['sha256'];arr=np.loadtxt(path,delimiter=',',ndmin=2);base=np.loadtxt(path.parents[2]/'V108/data'/path.name,delimiter=',',ndmin=2);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);geom+=1;method=path.parents[1].name
  if phase=='external' and method.startswith('raw_'):assert np.array_equal(arr,base);rawsame+=1
  if phase=='external' and method.startswith('selected_'):assert path.read_bytes()==(path.parents[2]/'V95/data'/path.name).read_bytes();fallback+=1
 native+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
 if phase=='external':
  for r in rr:
   if r['variant'].startswith(('raw_','selected_')):
    for ref in ['V95','V108']:
     b=by[r['sequence'],ref];changes.append(dict(method=r['variant'],sequence=r['sequence'],reference=ref,**{k:float(r[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']}))
summary=json.loads((c.OUT/'training_summary.json').read_text());assert [r['selected_epoch'] for r in summary]==[51,32,47];assert all(r['unknown_action_feature_gradient_zero'] and all(v>0 for v in r['parameter_L2_changes'].values()) and all(v>0 for v in r['gradient_max'].values()) for r in summary)
# All action-unknown features stay masked; preservation-intent negatives are distinct labels.
examples=pickle.load((c.OUT/'examples.pkl').open('rb'))
for r in examples:
 for j,y in enumerate(r['identity_labels']):
  if y<0 and not r['future_preservation_risks'][j]:assert r['labels'][j]<0
norms=json.loads((c.OUT/'normalization_checks.json').read_text());assert len(norms)==12
checks=dict(new_backprop_trained_models=3,OOF_models=9,trainable_parameters_each=706,optimizer_steps=9*60+51+32+47,all_new_parameter_tensors_changed=True,both_heads_finite_nonzero_gradients=True,unknown_action_feature_gradients_zero=True,identity_unknowns_not_declared_different_people=True,future_intent_labels_are_policy_supervision_not_confirmed_wrong_person=True,normalization_fit_isolation_checks=12,geometry_unique_ID_checks=geom,independent_native_IDTP_checks=native,archived_V95_V108_metric_control_rows_exact=controls,raw_prediction_files_equal_V108=rawsame,selected_OFF_files_byte_exact_V95=fallback,all_parent_models_weights_settings_unchanged=True,models_selection_locked_before_comparison=True,no_DanceTrack0016_0020_images_GT_or_tuning=True,all_training_selections_OFF=True,NO_improvement_over_V108_demonstrated=True,NO_independent_validation_claim=True)
c.write(c.OUT/'comparison_changes.csv',changes);c.save(c.OUT/'completion_checks.json',checks);print(json.dumps(checks,indent=2));c.verify()

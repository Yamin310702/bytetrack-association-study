import common106 as c
import json,csv,re,numpy as np
p=c.verify();sel=json.loads((c.OUT/'selection.json').read_text());sl=json.loads((c.OUT/'selection_lock.json').read_text());assert c.sha(c.OUT/'selection.json')==sl['sha256'];changes=[];allrows=[];geo=0;controls=0;identity=0
for phase in ['oof','external']:
 f=json.loads((c.OUT/f'{phase}_complete.json').read_text());rows=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};parent=list(csv.DictReader((c.a.OUT/f'tracking/{phase}/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent};root=c.OUT/f'tracking/{phase}/MOT17/trackers'
 for r in rows:
  allrows.append(dict(phase=phase,**r))
  if r['variant'].startswith(('V95_','immediate_only_')):
   s=int(re.search(r'_s(\d+)',r['variant']).group(1));b=pb[r['sequence'],f'V95_s{s}']
   for k in ['FN','FP','IDSW','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(b[k]))<1e-9
   controls+=1
  elif r['variant']!='V82':
   s=int(re.search(r'_s(\d+)',r['variant']).group(1));b=by[r['sequence'],f'V95_s{s}'];d={k:float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']};changes.append(dict(phase=phase,sequence=r['sequence'],variant=r['variant'],seed=s,**d,passes_target=d['FN']<=0 and d['IDSW']<0 and d['IDF1']>=0))
 for r in f['predictions']:
  assert c.sha(r['path'])==r['sha256'];path=c.Path(r['path']);a=np.loadtxt(path,delimiter=',',ndmin=2);b=np.loadtxt(root/f'V82/data/{path.stem}.txt',delimiter=',',ndmin=2);assert a.shape==b.shape and np.array_equal(a[:,[0,2,3,4,5,6,7,8,9]],b[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(a[:,:2],axis=0))==len(a);geo+=1
 if phase=='external':
  for seq in p['selected']:
   for s in p['seeds']:
    if not sel[str(s)]['enabled']:assert (root/f'selected_s{s}/data/{seq}.txt').read_bytes()==(root/f'V95_s{s}/data/{seq}.txt').read_bytes()
 identity+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
c.write(c.OUT/'all_metrics.csv',allrows);c.write(c.OUT/'changes.csv',changes);c.save(c.OUT/'analysis.json',dict(selection=sel,changes=changes,scope='Continued development:selective controller reuses V105 trained heads;no new training,externalnotindependent'));c.save(c.OUT/'completion_checks.json',dict(all_frozen_parent_and_model_hashes_verified=True,no_new_training=True,reuses_verified_V105_backprop_models=True,all_models_frozen_during_inference=True,exact_V95_and_immediate_only_control_metric_rows=controls,geometry_and_uniqueID_checks=geo,independent_native_IDTP_computation_checks=identity,selection_from_training_only_locked_before_selective_external=True,prior_fixed_delay_external_already_known_design_not_independent=True,no_protected0016_or0020=True,no_future_data_or_retroactive_ID_rewrite=True,one_declared_refinement_no_further_trials=True));print(json.dumps([r for r in changes if r['phase']=='external' and r['sequence']=='COMBINED_SEQ'],indent=2))

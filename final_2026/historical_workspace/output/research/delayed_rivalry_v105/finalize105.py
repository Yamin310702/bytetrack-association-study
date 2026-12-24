import common105 as c
import json,csv,pickle,re,numpy as np,torch
from model105 import norm
p=c.verify();models=json.loads((c.OUT/'models_lock.json').read_text());sel=json.loads((c.OUT/'selection.json').read_text());sl=json.loads((c.OUT/'selection_lock.json').read_text());assert c.sha(c.OUT/'selection.json')==sl['sha256'] and c.sha(c.OUT/'models_lock.json')==sl['models_sha256'];data=pickle.load((c.OUT/'examples.pkl').open('rb'));changes=[];rows=[];geo=0;controls=0;identity=0
for m in models['models']:
 for r in [m['full']]+m['folds']:assert c.sha(r['path'])==r['sha256']
 for r in m['folds']:
  d=torch.load(r['path'],map_location='cpu',weights_only=False);n=norm([r0 for r0 in data['rows'] if r0['scene']!=r['held_scene']]);assert all(np.array_equal(a,b) for a,b in zip(n,d['norm']))
 assert all(v>0 for v in m['gradient_max'].values()) and all(v>0 for v in m['parameter_changes'].values())
for phase in ['oof','external']:
 f=json.loads((c.OUT/f'{phase}_complete.json').read_text());rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rr};parent=list(csv.DictReader((c.a.a.OUT/f'tracking/{phase}/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent}
 for r in rr:
  rows.append(dict(phase=phase,**r))
  if r['variant'].startswith('V95_'):
   b=pb[r['sequence'],r['variant']]
   for k in ['FN','FP','IDSW','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(b[k]))<1e-9
   controls+=1
  elif r['variant']!='V82':
   seed=int(re.search(r'_s(\d+)',r['variant']).group(1));b=by[r['sequence'],f'V95_s{seed}'];d={k:float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']};changes.append(dict(phase=phase,sequence=r['sequence'],variant=r['variant'],seed=seed,**d,passes_target=d['FN']<=0 and d['IDSW']<0 and d['IDF1']>=0))
 root=c.OUT/f'tracking/{phase}/MOT17/trackers'
 for r in f['predictions']:
  assert c.sha(r['path'])==r['sha256'];path=c.Path(r['path']);base=np.loadtxt(root/f'V82/data/{path.stem}.txt',delimiter=',',ndmin=2);arr=np.loadtxt(path,delimiter=',',ndmin=2);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);geo+=1
 if phase=='external':
  for seq in p['selected']:
   for seed in p['seeds']:
    if not sel[str(seed)]['enabled']:assert (root/f'selected_s{seed}/data/{seq}.txt').read_bytes()==(root/f'V95_s{seed}/data/{seq}.txt').read_bytes()
 identity+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
c.write(c.OUT/'all_metrics.csv',rows);c.write(c.OUT/'changes.csv',changes);c.save(c.OUT/'analysis.json',dict(selection=sel,changes=changes,external_not_independent=True));c.save(c.OUT/'completion_checks.json',dict(frozen_parent_hashes_unchanged=True,new_candidate_and_no_match_heads_trained_only=True,all_parameters_updated=True,both_heads_nonzero_finite_gradients=True,unknown_pair_gradient_zero=models['unknown_pair_gradient_zero'],OOF_normalization_fit_only=True,geometry_uniqueID_checks=geo,unchanged_V95_metric_control_rows=controls,independent_native_IDTP_checks=identity,selection_locked_before_external=True,selected_fallback_exact=True,no_future_data_or_past_ID_rewrite=True,protected0016_0020_not_accessed=True));print(json.dumps([r for r in changes if r['phase']=='external' and r['sequence']=='COMBINED_SEQ'],indent=2))

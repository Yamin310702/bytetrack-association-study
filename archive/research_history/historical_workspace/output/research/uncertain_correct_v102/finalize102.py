import common102 as c
import json,csv,torch,numpy as np
from model102 import Judge
p=c.verify();lock=json.loads((c.OUT/'models_lock.json').read_text());selection=json.loads((c.OUT/'selection.json').read_text());allrows=[];changes=[];controls=0;identitychecks=0
for phase in ['oof','external']:
 f=json.loads((c.OUT/f'{phase}_complete.json').read_text())
 for r in f['predictions']:assert c.sha(r['path'])==r['sha256']
 rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rr}
 parent=list(csv.DictReader((c.a.OUT/f'tracking/{phase}/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent}
 for r in rr:
  allrows.append(dict(phase=phase,**r))
  if r['variant'].startswith('V95_'):
   b=pb[r['sequence'],r['variant']]
   for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']:assert abs(float(r[k])-float(b[k]))<1e-9
   controls+=1
  elif r['variant'].startswith('raw_'):
   seed=int(r['variant'].split('s')[1]);b=by[r['sequence'],f'V95_s{seed}'];d={k:float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag']};changes.append(dict(phase=phase,sequence=r['sequence'],seed=seed,**d,meets_target=d['FN']<0 and d['IDSW']<=0 and d['IDF1']>=0))
 identitychecks+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
 if phase=='external':
  root=c.OUT/'tracking/external/MOT17/trackers'
  for ch in f['checks']:
   for seed in p['seeds']:
    src='raw' if selection[str(seed)]['enabled'] else 'V95';a=np.loadtxt(root/f'selected_s{seed}/data/{ch["sequence"]}.txt',delimiter=',',ndmin=2);b=np.loadtxt(root/f'{src}_s{seed}/data/{ch["sequence"]}.txt',delimiter=',',ndmin=2);assert a.shape==b.shape and a.tobytes()==b.tobytes()
assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
assert c.sha(c.OUT/'models_lock.json')==json.loads((c.OUT/'selection_lock.json').read_text())['model_sha256']
trained=[]
for m in lock['models']:
 for file in [m['full']]+m['folds']:assert c.sha(file['path'])==file['sha256']
 d=torch.load(m['full']['path'],map_location='cpu',weights_only=False);torch.manual_seed(m['seed']);init=Judge(d['norm']);changed={k:not torch.equal(v,d['state_dict'][k]) for k,v in init.named_parameters()};assert all(changed.values());assert all(g>0 for g in m['gradient_max'].values());trained.append(dict(seed=m['seed'],parameters=m['parameters'],epoch=m['selected_epoch'],cutoff=m['cutoff'],every_parameter_updated=True,pair_and_no_match_gradients_nonzero=True))
c.write(c.OUT/'all_metrics.csv',allrows);c.write(c.OUT/'changes.csv',changes);c.save(c.OUT/'analysis.json',dict(training=trained,changes=changes,selection=selection,external_is_development=True));c.save(c.OUT/'completion_checks.json',dict(parent_hashes_unchanged=True,all_model_hashes_verified=True,unchanged_native_V95_control_rows=controls,independent_exact_IDTP_checks=identitychecks,all_baseline_predictions_byte_exact=True,stage_prior_pairs_reserved=True,selected_output_exact=True,training_only_models_calibration_selection=True,no_DanceTrack0016_or0020=True,new_backpropagation_verified=trained,unknown_feature_gradient_zero=lock['unknown_feature_gradient_zero']));print(json.dumps([r for r in changes if r['sequence']=='COMBINED_SEQ'],indent=2))

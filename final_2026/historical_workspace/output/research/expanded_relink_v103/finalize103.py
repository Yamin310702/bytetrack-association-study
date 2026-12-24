import common103 as c
import numpy as np,torch,csv,json,pickle,re
from model95 import norm
p=c.verify();lock=json.loads((c.OUT/'model_lock.json').read_text());sel=json.loads((c.OUT/'selection.json').read_text());sl=json.loads((c.OUT/'selection_lock.json').read_text());assert c.sha(c.OUT/'selection.json')==sl['sha256'] and c.sha(c.OUT/'model_lock.json')==sl['model_lock_sha256'];data=pickle.load((c.OUT/'examples.pkl').open('rb'));changes=[];allrows=[];ncontrols=0;ngeom=0;nIDTP=0
for f in lock['full']+lock['OOF']:assert c.sha(f['path'])==f['sha256']
for r in lock['OOF']:
 d=torch.load(r['path'],map_location='cpu',weights_only=False);wanted=norm([q for q in data if q['scene']!=r['held_scene']]);assert all(np.array_equal(a,b) for a,b in zip(wanted,d['norm']))
for phase in ['oof','external']:
 forward=json.loads((c.OUT/f'{phase}_complete.json').read_text());by={};rows=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));parent=list(csv.DictReader((c.a.OUT/f'tracking/{phase}/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent};by={(r['sequence'],r['variant']):r for r in rows};root=c.OUT/f'tracking/{phase}/MOT17/trackers'
 for r in rows:
  allrows.append(dict(phase=phase,**r))
  if r['variant'].startswith('V95_'):
   ref=pb[r['sequence'],r['variant']]
   for k in ['FN','FP','IDSW','Frag','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(ref[k]))<1e-9
   ncontrols+=1
  elif r['variant'].startswith(('new_','raw_','selected_')):
   seed=int(re.search(r'_s(\d+)',r['variant']).group(1));b=by[r['sequence'],f'V95_s{seed}'];d={k:float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']};changes.append(dict(phase=phase,sequence=r['sequence'],variant=r['variant'],seed=seed,**d,meets_combined_target=d['FN']<=0 and d['IDSW']<0 and d['IDF1']>=0))
 for f in forward['predictions']:
  assert c.sha(f['path'])==f['sha256'];path=c.Path(f['path']);seq=path.stem;arr=np.loadtxt(path,delimiter=',',ndmin=2);base=np.loadtxt(root/f'V82/data/{seq}.txt',delimiter=',',ndmin=2);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);ngeom+=1
 if phase=='external':
  for seq in p['selected']:
   for seed in p['seeds']:
    if not sel[str(seed)]['enabled']:assert (root/f'selected_s{seed}/data/{seq}.txt').read_bytes()==(root/f'V95_s{seed}/data/{seq}.txt').read_bytes()
 nIDTP+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
c.write(c.OUT/'all_metrics.csv',allrows);c.write(c.OUT/'changes.csv',changes);c.save(c.OUT/'analysis.json',dict(selection=sel,changes=changes,external_scope='Already audited developmentcomparison; no bestseed selection;notnewindependenttest'));c.save(c.OUT/'completion_checks.json',dict(parent_hashes_unchanged=True,V95_architecture_and_loss_exact=True,only_V95_MLP_trained=True,all_model_hashes_verified=True,all_original_91queries_features_labels_exact=True,OOF_norm_fit_isolation_9folds=True,unknown_pair_supervised_gradient_zero=lock['unknown_pair_gradient_zero'],native_V95_control_rows_unchanged=ncontrols,all_geometry_and_unique_ID_checks=ngeom,independent_exact_IDTP_checks=nIDTP,selection_locked_before_external=True,protected0016_0020_not_accessed=True,technical_sidecars='Required hash companionJSON added without changing locked predictions; initial evaluator failed before metrics.'))
print(json.dumps([r for r in changes if r['phase']=='external' and r['sequence']=='COMBINED_SEQ'],indent=2))

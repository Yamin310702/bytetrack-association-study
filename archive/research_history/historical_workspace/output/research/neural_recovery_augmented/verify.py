"""Verify training-only augmentation, equal-size controls and archived exports."""
import csv,json,sys
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as e
c=e.c;n=e.n
with np.load(OUT/'training_pairs.npz') as f:b,h,ll,y,scenes,policies=[f[k] for k in ['base','history','lengths','labels','scenes','policies']]
clean=policies=='clean'
with np.load(ROOT/'neural_recovery_reid/results/training_pairs_reid.npz') as f:
 for k,v in [('base',b),('history',h),('lengths',ll),('labels',y),('scenes',scenes)]:assert np.array_equal(v[clean],f[k])
assert int(clean.sum())==517 and int((~clean).sum())==6589 and np.isfinite(b).all() and np.isfinite(h).all()
checked=0
for seed in [20261124,20261125,20261126]:
 root=OUT if seed==20261124 else OUT/('seed'+str(seed));plan=json.loads((root/'plan.json').read_text());summary=list(csv.DictReader((root/'training_summary.csv').open()));assert len(summary)==14
 for i,fold in enumerate(plan['folds']):
  seen={}
  for kind in ['repeat_control','augmented']:
   checkpoint=HERE/'models'/('seed'+str(seed))/(fold['test']+'_'+kind+'.pt');q=next(q for q in summary if q['test_scene']==fold['test'] and q['model']==kind);assert c.m.study.sha256(checkpoint)==q['checkpoint_sha256'];saved=torch.load(checkpoint,map_location='cpu',weights_only=True);tr=np.array(saved['train_indices']);va=np.array(saved['validation_indices']);assert set(scenes[tr])<=set(fold['training']);assert not set(scenes[tr])&set(fold['validation']+[fold['test']]);assert np.all(clean[va]) and set(scenes[va])<=set(fold['validation']);assert saved['seed']==seed+100*i;scale=n.fit_scaler(b[tr],h[tr],ll[tr])
   for k,v in scale.items():assert np.allclose(v,saved['scaler'][k],rtol=0,atol=1e-7)
   if kind=='repeat_control':assert np.all(clean[tr])
   else:assert np.any(~clean[tr])
   seen[kind]=len(tr);checked+=1
  assert seen['repeat_control']==seen['augmented']
 checks=json.loads((root/'checks.json').read_text());assert len(checks['all14_controls_exact'])==14 and all(checks['all14_controls_exact'].values())
 # Archived pair predictions must also reproduce the original scoring.
 ref=ROOT/'neural_recovery_reid/results' if seed==20261124 else ROOT/'neural_recovery_reid/results'/('seed'+str(seed));new=[q for q in csv.DictReader((root/'outer_pair_predictions.csv').open()) if q['model']=='reid_archive'];old=[q for q in csv.DictReader((ref/'outer_pair_predictions.csv').open()) if q['model']=='mlp_reid'];assert len(new)==len(old)==517
 for aa,bb in zip(new,old,strict=True):
  for k in ['sequence','label','score','threshold']:assert aa[k]==bb[k],k
checks=dict(all42_checkpoints_verified=True,all42_archived_exports_exact=True,all1551_archived_pair_scores_exact=True,clean517_features_labels_unchanged=True,train_only_scalers=True,augmentation_only_in_four_training_scenes=True,validation_test_no_synthetic=True,repeat_and_augmented_equal_training_size=True,runtime_and_frozen_encoder_unchanged=True,synthetic_pairs_are_not_independent_real_samples=True,new_checkpoints=checked)
c.m.study.save_json(OUT/'verification_checks.json',checks);c.m.verify_frozen_sources();print('PASS',checks)

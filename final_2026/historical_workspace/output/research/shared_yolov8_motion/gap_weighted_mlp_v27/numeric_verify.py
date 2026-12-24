from pathlib import Path
import csv,json,numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent/'horizon_velocity_mlp_v26/results';z=np.load(OUT/'regression_predictions.npz');rows=list(csv.DictReader((OUT/'regression_metrics.csv').open()));assert int(np.__version__.split('.')[0])>=2;errors=[]
for r in rows:
 p=z[r['phase']+'_'+r['predictor']].astype(float);y=z[r['phase']+'_y'].astype(float);meta=z[r['phase']+'_meta'];mask=np.ones(len(y),bool) if r['subset']=='ALL' else meta[:,4]==int(r['subset'][3:]);e=p[mask]-y[mask];rmse=float(np.sqrt(np.mean(np.sum(e*e,axis=1))));a=np.abs(e);loss=float(np.where(a<.1,.5*a*a/.1,a-.05).mean());assert int(r['n'])==mask.sum();errors.append(max(abs(rmse-float(r['RMSE'])),abs(loss-float(r['SmoothL1']))))
assert max(errors)<1e-10
# Generate scene regression rows in precisely the existing inventory concatenation order.
scene_rows=[];inventory=json.loads((BASE/'data_inventory.json').read_text())
for phase in ['train','validation']:
 start=0
 for r in inventory:
  if r['phase']!=phase:continue
  n=r['examples'];y=z[phase+'_y'][start:start+n].astype(float)
  for method in ['KF','CV5']+[f'MLP_s{seed}' for seed in [20261201,20261202,20261203]]:
   p=z[phase+'_'+method][start:start+n].astype(float);e=p-y;scene_rows.append(dict(phase=phase,scene=r['scene'],method=method,n=n,RMSE=float(np.sqrt(np.mean(np.sum(e*e,axis=1))))))
  start+=n
 assert start==len(z[phase+'_y'])
with (OUT/'scene_regression.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(scene_rows[0]));w.writeheader();w.writerows(scene_rows)
(OUT/'numeric_checks.json').write_text(json.dumps(dict(numpy_version=np.__version__,all_Torch_float64_regression_rows_checked=len(rows),max_difference=max(errors),source_inventory_offsets_exact=True),indent=2));print('INDEPENDENT NUMERIC CHECKS PASS',len(rows),max(errors))
# Score BOTH frozen methods using the SAME train-derived weights, avoiding incomparable objectives.
old=np.load(BASE/'regression_predictions.npz');weights=json.loads((OUT/'gap_weights.json').read_text())['weights'];comparative=[]
for phase in ['train','validation']:
 for field in ['x','y','meta']:assert z[phase+'_'+field].shape==old[phase+'_'+field].shape and z[phase+'_'+field].tobytes()==old[phase+'_'+field].tobytes()
 meta=z[phase+'_meta'];y=z[phase+'_y'].astype(float);ww=np.array([weights[str(int(g))] for g in meta[:,4]])
 for method,arr in [('Uniform',old),('GapWeighted',z)]:
  for seed in [20261201,20261202,20261203]:
   p=arr[phase+f'_MLP_s{seed}'].astype(float);e=p-y;aa=np.abs(e);per=np.where(aa<.1,.5*aa*aa/.1,aa-.05).mean(1);weighted=float(np.sum(ww*per)/ww.sum());comparative.append(dict(phase=phase,model=method,seed=seed,weighted_SmoothL1=weighted,unweighted_SmoothL1=float(per.mean()),RMSE=float(np.sqrt(np.mean(np.sum(e*e,axis=1))))))
   if method=='GapWeighted' and phase=='validation':
    checkpoint=json.loads((OUT/'models'/f's{seed}'/'summary.json').read_text());assert abs(weighted-checkpoint['best_validation']['loss'])<1e-6
with (OUT/'common_weighted_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(comparative[0]));w.writeheader();w.writerows(comparative)
checks=json.loads((OUT/'numeric_checks.json').read_text());checks.update(both_methods_scored_with_identical_frozen_training_weights=True,all_selected_weighted_validation_losses_independently_match=True,old_and_new_training_validation_tensors_byte_exact=True);(OUT/'numeric_checks.json').write_text(json.dumps(checks,indent=2));print('COMMON WEIGHTED OBJECTIVE CHECK PASS')

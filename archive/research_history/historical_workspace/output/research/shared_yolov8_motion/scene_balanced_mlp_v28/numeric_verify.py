from pathlib import Path
import csv,json,numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent/'five_position_mlp_v24/results';z=np.load(OUT/'regression_predictions.npz');rows=list(csv.DictReader((OUT/'regression_metrics.csv').open()));assert int(np.__version__.split('.')[0])>=2;errors=[]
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
# Independent scene-count/formula check and per-scene-macro vs weighted-micro identity.
policy=json.loads((OUT/'scene_weights.json').read_text());training_rows=[r for r in inventory if r['phase']=='train'];n=sum(r['examples'] for r in training_rows);assert len(training_rows)==3;wparts=[]
for r in training_rows:
 assert np.load(OUT/r['path'])['x'].shape[0]==r['examples'];w=policy['weights'][r['scene']];assert abs(w-n/(3*r['examples']))<1e-14;assert abs(w*r['examples']-n/3)<1e-9;wparts.append(np.full(r['examples'],w))
ww=np.concatenate(wparts);assert abs(ww.mean()-1)<1e-14
macro_rows=[]
for seed in [20261201,20261202,20261203]:
 e=z[f'train_MLP_s{seed}'].astype(float)-z['train_y'].astype(float);aa=np.abs(e);per=np.where(aa<.1,.5*aa*aa/.1,aa-.05).mean(1);offset=0;parts=[]
 for r in training_rows:parts.append(float(per[offset:offset+r['examples']].mean()));offset+=r['examples']
 macro=float(np.mean(parts));weighted=float(np.mean(per*ww));assert abs(macro-weighted)<1e-14;macro_rows.append(dict(seed=seed,macro_scene_SmoothL1=macro,weighted_micro_SmoothL1=weighted))
checks=json.loads((OUT/'numeric_checks.json').read_text());checks.update(training_scene_counts_and_weights_independently_exact=True,scene_macro_loss_identity_all3models=True,validation_not_reweighted=True,macro_scores=macro_rows);(OUT/'numeric_checks.json').write_text(json.dumps(checks,indent=2));print('SCENE COUNTS AND MACRO LOSS EXACT')

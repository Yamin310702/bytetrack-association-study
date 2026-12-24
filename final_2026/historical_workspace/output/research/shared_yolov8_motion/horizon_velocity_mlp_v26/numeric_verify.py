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

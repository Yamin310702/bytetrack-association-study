"""Run with independent NumPy2 interpreter; no Torch dependency."""
from pathlib import Path
import numpy as np,json,csv,collections
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent/'five_position_mlp_v24/results'
assert int(np.__version__.split('.')[0])>=2
inv=json.loads((BASE/'data_inventory.json').read_text());plan=json.loads((BASE/'plan.json').read_text());old=list(csv.DictReader((OUT/'regression_buckets.csv').open()));lookup={(r['phase'],r['scene'],r['bucket'],r['group'],r['method']):r for r in old};rows=[];comparisons=0;maxdiff=0.;arrays={}
for r in inv:
 z=np.load(OUT/f"predictions_{r['phase']}_{r['scene']}.npz");x=z['x'];y=z['y'];meta=z['meta'];q=x[:,:10].reshape(-1,5,2).astype(float);times=x[:,10:15].astype(float);vel=np.diff(q,axis=1)/np.diff(times,axis=1)[:,:,None];speed=np.linalg.norm(vel,axis=2).mean(1);turn=np.linalg.norm(np.diff(vel,axis=1),axis=2).mean(1)
 gt=np.loadtxt(Path.home()/'Downloads/MOT17/train'/r['scene']/'gt/gt.txt',delimiter=',',ndmin=2);gtd={(int(a[0]),int(a[1])):a for a in gt};info=plan['training_scene_windows' if r['phase']=='train' else 'validation_windows'][r['scene']];heights=np.array([gtd[(info['first_original_frame']+int(a[1])-1,int(a[3]))][5] for a in meta]);groups=[('all','all',np.ones(len(x),bool))]
 groups += [('horizon',str(g),meta[:,4]==g) for g in [1,2,4,8]]
 groups += [('visibility',label,mask) for label,mask in [('low_<.3',meta[:,5]<.3),('mid_.3-.7',(meta[:,5]>=.3)&(meta[:,5]<.7)),('high_>=.7',meta[:,5]>=.7)]]
 groups += [('speed_WH_per_s',label,mask) for label,mask in [('slow_<.5',speed<.5),('medium_.5-2',(speed>=.5)&(speed<2)),('fast_>=2',speed>=2)]]
 groups += [('velocity_change_WH_per_s',label,mask) for label,mask in [('low_<.5',turn<.5),('medium_.5-2',(turn>=.5)&(turn<2)),('high_>=2',turn>=2)]]
 groups += [('GT_height_pixels',label,mask) for label,mask in [('small_<64',heights<64),('medium_64-128',(heights>=64)&(heights<128)),('large_>=128',heights>=128)]]
 methods=[k for k in z.files if k not in ['x','y','meta']]
 for bucket,label,mask in groups:
  if not mask.any():continue
  for method in methods:
   e=np.linalg.norm(z[method][mask].astype(float)-y[mask],axis=1);row=dict(phase=r['phase'],scene=r['scene'],bucket=bucket,group=label,method=method,n=int(mask.sum()),RMSE=float(np.sqrt(np.mean(e*e))),mean_endpoint_error=float(e.mean()),p90=float(np.quantile(e,.9)))
   key=(r['phase'],r['scene'],bucket,label,method)
   if key in lookup:
    for k in ['RMSE','mean_endpoint_error','p90']:
     diff=abs(float(lookup[key][k])-row[k]);maxdiff=max(maxdiff,diff);assert diff<1e-7,(key,k,diff)
    comparisons+=1
   rows.append(row)
 def collect(bucket,mask):
  for method in methods:arrays.setdefault((r['phase'],bucket,method),[]).append((z[method][mask].astype(float)-y[mask]).copy())
 collect('ALL',np.ones(len(x),bool))
 for g in [1,2,4,8]:collect(f'gap_{g}',meta[:,4]==g)
 for label,mask in [('height_<64',heights<64),('height_64-128',(heights>=64)&(heights<128)),('height_>=128',heights>=128)]:collect(label,mask)
def write(name,rs):
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
write('regression_buckets.csv',rows);pooled=[]
for (phase,bucket,method),parts in arrays.items():
 e=np.concatenate(parts);norm=np.linalg.norm(e,axis=1)
 if len(e):pooled.append(dict(phase=phase,group=bucket,method=method,n=len(e),RMSE=float(np.sqrt(np.mean(norm**2))),mean_endpoint_error=float(norm.mean())))
write('regression_pooled.csv',pooled)
history=json.loads((OUT/'runtime_histories.json').read_text());summary=list(csv.DictReader((OUT/'history_summary.csv').open()))
for r in summary:
 group=[a for a in history if a['phase']==r['phase'] and a['history_category']==r['category'] and a['MLP_error_WH'] is not None];assert len(group)==int(r['labelled_queries'])
 for method in ['MLP','KF']:assert abs(np.sqrt(np.mean([a[method+'_error_WH']**2 for a in group]))-float(r[method+'_RMSE_WH']))<1e-10
switches=json.loads((OUT/'switch_audit.json').read_text());matrices=json.loads((OUT/'switch_cost_matrices.json').read_text());assert len(switches)==166
# Confirm archived CLEAR switch counts and exact-matrix evidence for classifications.
for phase in ['validation','evaluation']:
 clear=list(csv.DictReader((BASE/'tracking'/phase/'CLEAR_matches.csv').open()));actual=[a for a in clear if a['variant']=='s20261201_r640_MLP' and a['IDSW']=='True'];assert len(actual)==sum(a['phase']==phase for a in switches)
for a in matrices:
 mat=np.array(a['IoU']);assert mat.shape==(len(a['track_ids']),len(a['detection_indices']))
 for i,j in a['selected_pairs']:assert mat[i,j]>=a['minimum']
checks=dict(numpy_version=np.__version__,Torch_and_NumPy2_rows_checked=comparisons,max_numeric_difference=maxdiff,all_history_summary_values_independently_verified=True,all_166_native_CLEAR_switches_accounted=True,all_selected_matching_pairs_pass_actual_gate=True,GT_only_offline=True)
(OUT/'numeric_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks))
from scipy.optimize import linear_sum_assignment
for a in matrices:
 mat=np.array(a['IoU']);nr,nc=mat.shape;cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(mat>=a['minimum'],-(min(nr,nc)+1+mat),0.)
 ii,jj=linear_sum_assignment(cost);opt=float(cost[ii,jj].sum());actual=-sum(min(nr,nc)+1+mat[i,j] for i,j in a['selected_pairs']);assert abs(actual-opt)<1e-9
for r in switches:
 for st in r['stage_checks']:
  a=next(a for a in matrices if a['phase']==r['phase'] and a['scene']==r['scene'] and a['frame']==r['frame'] and a['GT_id']==r['GT_id'] and a['old_track']==r['old_track'] and a['stage']==st['stage']);mat=np.array(a['IoU'])
  for d in st['target_candidates']:
   if d['assigned_track'] is not None:d['assigned_track_IoU']=float(mat[a['track_ids'].index(d['assigned_track']),a['detection_indices'].index(d['detection_index'])])
(OUT/'switch_audit.json').write_text(json.dumps(switches,indent=2));checks['SciPy_global_assignment_objectives_verified']=len(matrices);(OUT/'numeric_checks.json').write_text(json.dumps(checks,indent=2));print('GLOBAL ASSIGNMENT OBJECTIVES VERIFIED',len(matrices))

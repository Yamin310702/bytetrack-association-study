"""Frozen-model post-hoc diagnosis. No training or setting selection; GT offline only."""
from pathlib import Path
import sys,json,csv,collections,copy,os
HERE=Path(__file__).resolve().parent;BASE=HERE.parent/'five_position_mlp_v24';sys.path.insert(0,str(BASE))
import settings_five as s
from network_five import load
from runtime_five import centres
from features_five import vector,cv5
from collect_five import owner
from train_five import data
from audited_tracker import Tracker
import numpy as np,torch
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
def save(name,obj):s.save(OUT/name,obj)
def write(name,rows):s.write(OUT/name,rows)
def valid_target(gt,gid):
 r=gt[(gt[:,1]==gid)&(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,4]>0)&(gt[:,5]>0)]
 return r[0] if len(r)==1 else None

def regression():
 rows=[];inventory=json.loads((s.OUT/'data_inventory.json').read_text());models=[load(s.OUT/'models'/f's{seed}'/'best.pt')[0].eval() for seed in s.SEEDS]
 for r in inventory:
  z=np.load(s.OUT/r['path']);x=torch.from_numpy(z['x'].copy());y=z['y'].astype(float);kf=z['KF'].astype(float);meta=z['meta'];cv=np.array([cv5(v) for v in z['x']]);preds={}
  with torch.no_grad():
   for seed,m in zip(s.SEEDS,models):preds[f'MLP_{seed}']=m(x).numpy().astype(float)
  preds.update(KF=kf,CV5=cv)
  np.savez_compressed(OUT/f"predictions_{r['phase']}_{r['scene']}.npz",x=z['x'],y=y,meta=meta,**preds)
  # Source motion is observed, including irregular time spacing. Frame speed is normalized by source WH.
  q=z['x'][:,:10].reshape(-1,5,2).astype(float);t=z['x'][:,10:15].astype(float);vel=np.diff(q,axis=1)/np.diff(t,axis=1)[:,:,None];speed=np.linalg.norm(vel,axis=2).mean(1);turn=np.linalg.norm(np.diff(vel,axis=1),axis=2).mean(1)
  groups=[('all','all',np.ones(len(x),bool))]
  groups += [('horizon',str(g),meta[:,4]==g) for g in s.GAPS]
  groups += [('visibility',label,mask) for label,mask in [('low_<.3',meta[:,5]<.3),('mid_.3-.7',(meta[:,5]>=.3)&(meta[:,5]<.7)),('high_>=.7',meta[:,5]>=.7)]]
  # Fixed normalized speed and velocity-change buckets, not fitted to errors.
  groups += [('speed_WH_per_s',label,mask) for label,mask in [('slow_<.5',speed<.5),('medium_.5-2',(speed>=.5)&(speed<2)),('fast_>=2',speed>=2)]]
  groups += [('velocity_change_WH_per_s',label,mask) for label,mask in [('low_<.5',turn<.5),('medium_.5-2',(turn>=.5)&(turn<2)),('high_>=2',turn>=2)]]
  for bucket,label,mask in groups:
   if not mask.any():continue
   for method,pred in preds.items():
    e=torch.linalg.vector_norm(torch.from_numpy(pred[mask].copy()).double()-torch.from_numpy(y[mask].copy()).double(),dim=1);rows.append(dict(phase=r['phase'],scene=r['scene'],bucket=bucket,group=label,method=method,n=int(mask.sum()),RMSE=float(e.square().mean().sqrt()),mean_endpoint_error=float(e.mean()),p90=float(torch.quantile(e,.9))))
 write('regression_buckets.csv',rows)

def replay():
 torch.set_num_threads(1);model,_=load(s.OUT/'models/s20261201/best.pt');model.eval().requires_grad_(False)
 histories=[];switches=[];parity=[];matrices=[]
 for phase in ['validation','evaluation']:
  clear=list(csv.DictReader((s.OUT/'tracking'/phase/'CLEAR_matches.csv').open()))
  for scene,info in s.split(phase).items():
   gt=np.loadtxt(s.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};z=np.load(s.cache_path(phase,scene));tracker=Tracker(info['fps'],0,None);exports=[];stages={};pre={};detframes={}
   def hook(f,stage,pool,indices,minimum,overlap,pairs,predictions):
    stages.setdefault(f,[]).append(dict(stage=stage,track_ids=[t.id for t in pool],indices=list(indices),minimum=minimum,IoU=overlap.copy(),pairs=list(pairs)))
   tracker.audit_hook=hook
   for f in range(1,info['validation_frames']+1):
    b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]].astype(float);detframes[f]=b;gr=gts.get(info['first_original_frame']+f-1,np.empty((0,9)));pred,_=centres(tracker,f,info['fps'],'MLP',model)
    snapshots={}
    for tr in tracker.tracks:
     if not tr.confirmed or len(tr.history)<5 or not 1<=f-tr.last_seen<=8:continue
     hist=tr.history[-5:];owners=[owner(h[1],gts.get(info['first_original_frame']+h[0]-1,np.empty((0,9)))) for h in hist];cat='clean' if owners[0] is not None and all(k==owners[0] for k in owners) else ('mixed_known' if len(set(k for k in owners if k is not None))>1 else 'ambiguous')
     row=dict(phase=phase,scene=scene,frame=f,track=tr.id,gap=f-tr.last_seen,history_category=cat,owners=owners,last_owner=owners[-1],MLP_error_px=None,KF_error_px=None,MLP_error_WH=None,KF_error_WH=None)
     if owners[-1] is not None:
      target=valid_target(gr,owners[-1])
      if target is not None:
       gc=target[2:4]+target[4:6]/2;wh=hist[-1][1][2:]-hist[-1][1][:2];kc=(tr.filter.F@tr.filter.x)[:2];nc=pred.get(tr.id,kc)
       row.update(MLP_error_px=float(np.linalg.norm(nc-gc)),KF_error_px=float(np.linalg.norm(kc-gc)),MLP_error_WH=float(np.linalg.norm((nc-gc)/wh)),KF_error_WH=float(np.linalg.norm((kc-gc)/wh)))
     histories.append(row);snapshots[tr.id]=row
    pre[f]=snapshots
    out=tracker.update(b,np.zeros((len(b),64),np.float32),pred);exports.extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out])
   archived=np.loadtxt(s.OUT/'tracking'/phase/'MOT17/trackers/s20261201_r640_MLP/data'/f'{scene}.txt',delimiter=',',ndmin=2);a=np.array(exports,float);assert a.shape==archived.shape and a.tobytes()==archived.tobytes();parity.append(dict(phase=phase,scene=scene,frames=info['validation_frames'],exact_archived_output=True))
   bygt={}
   for r in clear:
    if r['variant']=='s20261201_r640_MLP' and r['sequence']==scene:bygt.setdefault(int(r['gt_id']),[]).append(r)
   for gid,seq in bygt.items():
    seq.sort(key=lambda r:int(r['frame']))
    for j,r in enumerate(seq):
     if r['IDSW']!='True':continue
     assert j>0;f=int(r['frame']);old=int(seq[j-1]['track_id']);new=int(r['track_id']);b=detframes[f];gr=gts.get(info['first_original_frame']+f-1,np.empty((0,9)));target=valid_target(gr,gid);ious=s.iou_matrix([np.r_[target[2:4],target[2:4]+target[4:6]]],b[:,:4])[0] if target is not None else np.zeros(len(b));candidates=np.flatnonzero(ious>=.5).tolist();eligible=[k for k in candidates if b[k,4]>=tracker.config.low];observations=pre.get(f,{}).get(old)
     record=dict(phase=phase,scene=scene,frame=f,original_frame=info['first_original_frame']+f-1,GT_id=gid,old_track=old,new_track=new,GT_match_gap=f-int(seq[j-1]['frame']),eligible_five_history=observations is not None,history_category=observations['history_category'] if observations else 'not_eligible',source_owners=observations['owners'] if observations else [],clean_history_matches_target=bool(observations and observations['history_category']=='clean' and observations['last_owner']==gid),GT_detection_candidates=len(candidates),above_floor_candidates=len(eligible),max_GT_detection_IoU=float(ious.max()) if len(ious) else 0,stage_checks=[])
     for st in stages.get(f,[]):
      if old not in st['track_ids']:continue
      ri=st['track_ids'].index(old);selected={int(i):int(k) for i,k in st['pairs']};details=[]
      for det in eligible:
       if det not in st['indices']:continue
       ci=st['indices'].index(det);rival=next((st['track_ids'][i] for i,k in st['pairs'] if k==ci),None);v=float(st['IoU'][ri,ci]);details.append(dict(detection_index=det,GT_IoU=float(ious[det]),score=float(b[det,4]),old_track_IoU=v,passes_gate=v>=st['minimum'],assigned_track=rival,old_track_assigned_to_this=rival==old))
      record['stage_checks'].append(dict(stage=st['stage'],minimum=st['minimum'],target_candidates=details,old_track_selected_detection=st['indices'][selected[ri]] if ri in selected else None))
      matrices.append(dict(phase=phase,scene=scene,frame=f,GT_id=gid,old_track=old,stage=st['stage'],minimum=st['minimum'],track_ids=st['track_ids'],detection_indices=st['indices'],IoU=st['IoU'].tolist(),selected_pairs=st['pairs']))
     flat=[d for stage in record['stage_checks'] for d in stage['target_candidates']];passed=[d for d in flat if d['passes_gate']]
     # Priority-ordered diagnostic categories describe the exact frame, not sole causal explanations.
     if not candidates:reason='no_GT_box_IoU_.5'
     elif not eligible:reason='all_GT_candidates_below_floor'
     elif not record['stage_checks']:reason='old_track_absent_from_nonempty_matching_stages'
     elif not flat:reason='GT_candidates_not_available_to_old_track_stage'
     elif not passed:reason='old_track_IoU_gate_rejected_all_available_GT_candidates'
     elif any(d['assigned_track'] not in (None,old) for d in passed):reason='eligible_GT_candidate_assigned_to_rival'
     elif any(d['assigned_track']==old for d in passed):reason='old_track_got_GT_candidate_but_evaluator_switched'
     else:reason='eligible_GT_candidate_not_assigned_to_old_track'
     record['diagnostic_category']=reason;switches.append(record)
   print('REPLAY EXACT',phase,scene,'switches',sum(q['scene']==scene for q in switches),flush=True)
 save('runtime_histories.json',histories);save('switch_audit.json',switches);save('switch_cost_matrices.json',matrices);save('replay_checks.json',parity)
 summary=[]
 for phase in ['validation','evaluation']:
  for cat in ['clean','mixed_known','ambiguous']:
   rows=[r for r in histories if r['phase']==phase and r['history_category']==cat];valid=[r for r in rows if r['MLP_error_WH'] is not None];summary.append(dict(phase=phase,category=cat,queries=len(rows),labelled_queries=len(valid),MLP_RMSE_WH=float(np.sqrt(np.mean([r['MLP_error_WH']**2 for r in valid]))) if valid else None,KF_RMSE_WH=float(np.sqrt(np.mean([r['KF_error_WH']**2 for r in valid]))) if valid else None))
 write('history_summary.csv',summary);write('switch_summary.csv',[dict(phase=phase,category=k,count=v) for phase in ['validation','evaluation'] for k,v in collections.Counter(r['diagnostic_category'] for r in switches if r['phase']==phase).items()]);save('checks.json',dict(all_replays_exact=True,all_IDSW_audited=True,GT_only_posthoc=True,no_model_or_policy_changes=True,total_switches=len(switches),total_eligible_queries=len(histories)))
if __name__=='__main__':
 torch.set_num_threads(1);regression();replay()

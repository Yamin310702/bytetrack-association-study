"""Independent supervision/scaler/fold/checkpoint/selection and complete-frame checks."""
import json
from collections import Counter
import numpy as np
import torch
import common as a
from network import fit_scaler,RankMLP


def main():
 plan=a.verify();assert json.loads((a.OUT/'checks.json').read_text())['models_trained']==21
 with np.load(a.OUT/'groups.npz') as z:p,q,y,o,scenes,frames,pos,candidates=[z[k] for k in ['pair','query','labels','offsets','scenes','frames','positive','candidate_rows']]
 assert p.shape==(847,18) and q.shape==(367,9) and len(o)==368 and o[-1]==847
 assert np.isfinite(p).all() and np.isfinite(q).all() and set(y)=={-1,0,1};assert (y==1).sum()==265 and (y==0).sum()==364 and (y==-1).sum()==218
 metadata=a.read(a.OUT/'group_metadata.csv');assert len(metadata)==367
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());offset_cache={}
 for scene in split:
  with np.load(a.SOURCE/'cache'/(scene+'.npz')) as z:offset_cache[scene]=z['offsets']
 for idx in range(367):
  lo,hi=o[idx:idx+2];yy=y[lo:hi];assert len(yy)>0 and pos[idx]==(yy==1).any()
  if not pos[idx]:assert (yy==0).all(),'Unverified no-match target'
  m=metadata[idx];assert int(m['group_id'])==idx and m['sequence']==scenes[idx] and int(m['frame'])==frames[idx]
  assert int(m['max_observation_frame'])<frames[idx] and int(m['gallery_frame'])<frames[idx]
  offsets=offset_cache[scenes[idx]];assert ((candidates[lo:hi]>=offsets[frames[idx]-1])&(candidates[lo:hi]<offsets[frames[idx]])).all()
  assert np.allclose(p[lo:hi,15],np.log1p(hi-lo),atol=1e-6) and abs(q[idx,3]-np.log1p(hi-lo))<1e-6
  assert abs(q[idx,4]-p[lo:hi,0].max())<1e-6 and abs(q[idx,6]-p[lo:hi,2].max())<1e-6
 fits=a.read(a.OUT/'training_summary.csv');assert len(fits)==21 and len(list(a.MODELS.glob('*.pt')))==21;coverage=Counter()
 for f in fits:
  fold=next(z for z in plan['folds'] if z['test']==f['test_scene']);path=a.MODELS/f"{f['test_scene']}_s{f['seed']}.pt";assert a.sha(path)==f['checkpoint_sha256'];cp=torch.load(path,map_location='cpu',weights_only=True);net=RankMLP();net.load_state_dict(cp['state_dict']);assert sum(x.numel() for x in net.parameters())==1330
  ids=np.array(cp['train_indices']);expected=np.flatnonzero(np.isin(scenes,fold['training']));assert np.array_equal(ids,expected);assert not set(scenes[ids])&set(fold['validation']+[fold['test']]);assert len(ids)==int(f['train_groups'])
  rows=np.concatenate([np.arange(o[i],o[i+1]) for i in ids]);scale=fit_scaler(p[rows],q[ids])
  for key,value in scale.items():assert np.array_equal(value,np.array(cp['scaler'][key],np.float32))
  for i in ids:coverage[int(i),int(f['seed'])]+=1
 assert set(coverage.values())=={4} and len(coverage)==367*3
 sweep=a.read(a.OUT/'inner_validation_sweep.csv');choices=a.read(a.OUT/'selected_models.csv');assert len(sweep)==126 and len(choices)==21
 for c in choices:
  pool=[r for r in sweep if r['test_scene']==c['test_scene'] and r['seed']==c['seed']]
  best=max(pool,key=lambda r:(float(r['IDF1']),float(r['HOTA']),-int(r['IDSW']),{'F1':2,'prior':1,'learned':0}[r['kind']],float(r['bias'])))
  assert best['kind']==c['kind'] and best['bias']==c['bias']
  cp=torch.load(a.MODELS/f"{c['test_scene']}_s{c['seed']}.pt",map_location='cpu',weights_only=True);assert cp['selected_kind']==c['kind'] and cp['selected_bias']==float(c['bias'])
  if c['kind']!='learned':
   name='F1_reference' if c['kind']=='F1' else 'Appearance_prior080_no_margin';assert (a.OUT/'MOT17/trackers'/f"MLP_s{c['seed']}_validation_selected"/'data'/(c['test_scene']+'.txt')).read_bytes()==(a.OUT/'MOT17/trackers'/name/'data'/(c['test_scene']+'.txt')).read_bytes()
 for scene in split:assert (a.OUT/'controls/zero_residual_control/data'/(scene+'.txt')).read_bytes()==(a.PROBE/'results/tracking_baseline/MOT17/trackers/broad_cos080_no_margin/data'/(scene+'.txt')).read_bytes()
 metrics=a.read(a.OUT/'combined_metrics.csv');frame=a.read(a.OUT/'frame_audit.csv');assert len(metrics)==10 and len(frame)==26520 and len(a.read(a.OUT/'metrics.csv'))==80
 for method in {r['variant'] for r in frame}:
  total=Counter()
  for r in frame:
   if r['variant']==method:total.update(FP=int(r['FP']),FN=int(r['FN']),IDSW=int(r['IDSW']))
  row=next(r for r in metrics if r['variant']==method)
  for key in ['FP','FN','IDSW']:assert total[key]==int(row[key])
  for scene,info in split.items():
   assert [int(r['frame']) for r in frame if r['variant']==method and r['sequence']==scene]==list(range(1,info['validation_frames']+1))
   path=a.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');md=json.loads(path.with_suffix('.json').read_text());assert a.sha(path)==md['prediction_sha256'] and a.sha(a.SOURCE/'cache'/(scene+'.npz'))==md['cache_sha256']
 result=dict(all21_checkpoint_hashes_and_reloads_verified=True,all21_scalers_recomputed_train_groups_only=True,all367_groups_train_covered4folds_per_seed=True,all21_selection_choices_recomputed_inner_only=True,
  all146_no_match_groups_complete_and_other_person_only=True,all218_unknown_labels_never_guessed_negative=True,all_group_feature_summary_and_detection_rows_verified=True,all_group_history_gallery_frames_strictly_past=True,
  all7_actual_zero_prior_controls_exact=True,all10_methods_all2652frames=True,all26520_frame_totals_match=True,original_frozen_protocol_valid=True)
 a.save(a.OUT/'delivery_checks.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Independent inventory, fold, normalizer, inner-selection, checkpoint and frame audit."""
import json
from collections import Counter
import numpy as np
import torch
import common as a
from residual_network import fit_scaler


def main():
 plan=a.verify();checks=json.loads((a.OUT/'checks.json').read_text());assert checks['models_trained']==70
 fits=a.read(a.OUT/'training_summary.csv');assert len(fits)==70 and len(list(a.MODELS.glob('*.pt')))==70
 cases=a.read(a.OUT/'all_lost_candidates.csv');post=a.read(a.OUT/'all_post_frame_lost.csv');episodes=a.read(a.OUT/'all_lost_episodes.csv');sim=a.read(a.OUT/'simulated_gap_audit.csv')
 assert len(cases)==4357 and len(post)==4531 and len(episodes)==261
 assert sum(int(q['lost_frames']) for q in episodes)==len(post)
 assert len(post)-len(cases)==sum(q['end_reason'] in ['expired','window_end'] for q in episodes)
 with np.load(a.OUT/'training_geometry.npz') as z:b,h,ll,y,scenes,states,tids,frames,anchors,gaps=[z[k] for k in ['base','history','lengths','targets','scenes','states','track_ids','frames','anchor_frames','gaps']]
 assert (states=='actual').sum()==913 and (states=='simulated').sum()==18624
 actual=set(np.flatnonzero(states=='actual'));labeled={int(q['sample_row']) for q in cases if int(q['sample_row'])>=0};assert labeled==actual
 assert len({(q['sequence'],q['track_id'],q['frame']) for q in cases})==len(cases)
 for q in cases:
  idx=int(q['sample_row'])
  if idx>=0:assert scenes[idx]==q['sequence'] and tids[idx]==int(q['track_id']) and frames[idx]==int(q['frame']) and anchors[idx]==int(q['last_seen'])
 assert all(int(q['max_feature_frame'])==int(q['anchor_frame'])<int(q['target_frame']) for q in sim)
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
 assert np.isfinite(b).all() and np.isfinite(h).all() and np.isfinite(y).all() and (frames>anchors).all()
 for scene,info in split.items():
  ids=scenes==scene;assert np.allclose(b[ids,6],gaps[ids]/info['fps'],atol=1e-6)
  rows=np.flatnonzero(ids);assert np.allclose(h[rows,ll[rows]-1,5],(frames[rows]-anchors[rows])/info['fps'],atol=1e-6)
 sweeps=a.read(a.OUT/'validation_sweep.csv');chosen=a.read(a.OUT/'selected_models.csv');assert len(sweeps)==280 and len(chosen)==35
 for q in chosen:
  pool=[r for r in sweeps if r['test_scene']==q['test_scene'] and r['seed']==q['seed']]
  best=max(pool,key=lambda r:(float(r['IDF1']),float(r['HOTA']),-int(r['IDSW']),-float(r['gain']),r['arm']=='actual'))
  assert q['arm']==best['arm'] and float(q['gain'])==float(best['gain'])
 coverage=Counter()
 for q in fits:
  fold=next(f for f in plan['folds'] if f['test']==q['test_scene']);path=a.MODELS/f"{q['test_scene']}_{q['arm']}_s{q['seed']}.pt";assert a.sha(path)==q['checkpoint_sha256']
  checkpoint=torch.load(path,map_location='cpu',weights_only=True);ids=np.array(checkpoint['train_indices']);assert checkpoint['parameters']==2244
  assert set(scenes[ids])<=set(fold['training']) and not set(scenes[ids])&set(fold['validation']+[fold['test']])
  expected_actual=set(np.flatnonzero(np.isin(scenes,fold['training'])&(states=='actual')));assert set(ids[states[ids]=='actual'])==expected_actual
  if q['arm']=='actual':assert (states[ids]=='actual').all()
  else:
   assert (states[ids]=='simulated').sum()<=4*len(expected_actual)
   counts=Counter((scenes[i],int(tids[i]),int(gaps[i])) for i in ids if states[i]=='simulated');assert max(counts.values())<=4
  expected_scaler=fit_scaler(b[ids],h[ids],ll[ids])
  for k,v in expected_scaler.items():assert np.array_equal(v,np.array(checkpoint['scaler'][k],np.float32))
  if int(q['best_epoch'])==0:
   assert torch.equal(checkpoint['state_dict']['head.2.weight'],torch.zeros_like(checkpoint['state_dict']['head.2.weight']))
   assert torch.equal(checkpoint['state_dict']['head.2.bias'],torch.zeros_like(checkpoint['state_dict']['head.2.bias']))
  for i in expected_actual:coverage[int(i),q['arm'],int(q['seed'])]+=1
 assert set(coverage.values())=={4};assert len(coverage)==913*2*5
 inventory=a.read(a.OUT/'replay_inventory.csv');assert len(inventory)==112 and sum(int(q['frames']) for q in inventory)==42432
 metricrows=a.read(a.OUT/'metrics.csv');assert len(metricrows)==128
 framesrows=a.read(a.OUT/'frame_audit.csv');assert len(framesrows)==42432
 count=Counter((q['variant'],q['sequence']) for q in framesrows)
 assert len(count)==112 and all(n==split[s]['validation_frames'] for (m,s),n in count.items())
 for method in {q['variant'] for q in framesrows}:
  for scene,info in split.items():assert [int(q['frame']) for q in framesrows if q['variant']==method and q['sequence']==scene]==list(range(1,info['validation_frames']+1))
 a.save(a.OUT/'delivery_checks.json',dict(models=70,seeds=5,all913_actual_labels_used_in_each_training_arm_when_scene_is_training=True,
  all913_actual_samples_covered_in4_training_folds_per_arm_seed=True,all_checkpoint_hashes_verified=True,all70_scalers_recomputed_train_only=True,
  all35_arm_gain_choices_recomputed_inner_only=True,all_simulated_inputs_past_anchor_only=True,all_lost_states_and_episodes_accounted_for=True,
  complete_model_frame_rows=42432,metric_rows=128,folds_disjoint=True,epoch0_fallbacks_verified=True,frozen_protocol_valid=True))
 print((a.OUT/'delivery_checks.json').read_text())


if __name__=='__main__':main()

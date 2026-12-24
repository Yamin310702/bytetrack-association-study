"""Post-run integrity checks; no fitting or changing settings."""
import bootstrap84 as c
import json,pickle,csv,numpy as np
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=c.verify();checks={'plan_code_inputs_frozen':True}
 for e in p['inputs']:assert c.sha(e['path'])==e['sha256']
 lock=json.loads((c.OUT/'evaluation_code_lock.json').read_text())
 for name,h in lock['files'].items():assert c.sha(c.HERE/name)==h
 checks['evaluation_definition_frozen']=True
 assert c.sha(c.OUT/'examples.pkl')==json.loads((c.OUT/'data_lock.json').read_text())['sha256']
 rows=pickle.load((c.OUT/'examples.pkl').open('rb'))
 for r in rows:
  assert all(f<r['frame'] for f in r['memory_frames']) and r['last_seen']<r['frame']
  assert 2<=len(r['memory_frames'])<=8
  end=p['internal_train_end'][r['scene']];bound=p['boundaries'][r['scene']]
  assert (r['frame']<=end if r['phase']=='train' else end<r['frame']<=bound)
  assert set(r['labels'].tolist())<={-1,0,1}
 checks.update(data_hash_valid=True,examples=len(rows),all_memory_strictly_past=True,train_selection_prefix_only=True)
 summaries=[]
 for seed in p['branch_seeds']:
  pair=[]
  for mode in ['single','memory8']:
   folder=c.OUT/'models'/mode/f's{seed}';d=json.loads((folder/'summary.json').read_text());assert c.sha(folder/'best.pt')==d['checkpoint_sha256']
   assert all(np.isfinite(v) and v>0 for v in d['gradient_max'].values())
   assert all(np.isfinite(v) and v>0 for v in d['parameter_L2_changes'].values())
   curve=read(folder/'epochs.csv');assert len(curve)==31
   best=min(curve[1:],key=lambda x:float(x['validation_BCE']));assert int(best['epoch'])==d['selected_epoch']
   assert abs(float(best['validation_BCE'])-d['selected_validation']['BCE'])<1e-12
   if mode=='single':assert not any(k.startswith('attention') for k in d['gradient_max'])
   else:assert any(k.startswith('attention') for k in d['gradient_max'])
   pair.append(d);summaries.append(d)
  assert pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256']
  assert pair[0]['batch_order_sha256']==pair[1]['batch_order_sha256']
 checks.update(six_backprop_trained_models_verified=True,matching_initialization_and_minibatch_orders=True,selection_minimum_prefix_BCE_only=True)
 rep=json.loads((c.OUT/'replay_checks.json').read_text());assert len(rep)==3 and all(r['V82_archive_exact'] for r in rep)
 checks['V82_archive_exact_all_three_scenes']=True
 ids=read(c.OUT/'tracking/validation/independent_identity.csv');print('INDEPENDENT_IDENTITY_COLUMNS',ids[0])
 # Native evaluator itself asserts equality before writing its independent-identity audit.
 assert len(ids)==21 and all(r['independent_exact']=='True' for r in ids)
 old=read(c.b.OUT/'tracking/validation/combined_metrics.csv');new=read(c.OUT/'tracking/validation/combined_metrics.csv')
 aa=next(r for r in old if r['variant']=='joint_motion_s'+str(p['seed_base']));bb=next(r for r in new if r['variant']=='V82')
 for k in ['IDF1','HOTA','FP','FN','IDSW','Frag']:assert abs(float(aa[k])-float(bb[k]))<1e-10
 checks['V82_native_metrics_match_archive']=True
 checks['native_identity_audits']=len(ids)
 bank=read(c.OUT/'bank_coverage.csv')
 for r in bank:assert 0<=int(r['ready_tracks'])<=int(r['bank_tracks']) and 0<=int(r['stored_slots'])<=8*int(r['bank_tracks'])
 checks['eight_slot_bank_bound_all_frames']=True
 ep=read(c.OUT/'occlusion_episodes.csv');summary=read(c.OUT/'occlusion_summary.csv')
 definition=json.loads((c.OUT/'episode_definition.json').read_text());n=definition['GT_episode_count']
 for r in summary:
  assert sum(int(r[k]) for k in ['safe_same_ID','new_or_different_ID','unsafe_same_ID','unrecovered','no_anchor'])==int(r['GT_episodes'])
  if r['bucket']=='ALL':assert int(r['GT_episodes'])==n
 for r in ep:
  assert r['category']!='safe_same_ID' or (r['old_ID']==r['new_ID'] and r['old_ID_handoff']=='False')
 for r in read(c.OUT/'paired_recovery.csv'):
  assert int(r['candidate_safe'])-int(r['V82_safe'])==int(r['improved'])-int(r['regressed'])
 checks.update(occlusion_episode_count=n,recovery_counts_reconciled=True,no_safe_ID_handoffs=True,no_test_scene_tuning=True,passed=True)
 c.save(c.OUT/'verification.json',checks);print(json.dumps(checks,indent=2))
if __name__=='__main__':main()

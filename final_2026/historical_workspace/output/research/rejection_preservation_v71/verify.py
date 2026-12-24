import common as c
import retarget as rt
import json,pickle,csv,re
import numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=rt.verify();checks=json.loads((c.OUT/'collection_checks.json').read_text());assert len(checks)==18 and all(r['observer_plain_exact'] for r in checks) and sum(r['frames'] for r in checks)==16722;lock=json.loads((c.OUT/'collection_lock.json').read_text());stats=json.loads((c.OUT/'collection_stats.json').read_text());seen=set()
 for e in p['full_inputs']:assert c.sha(e['GT'])==e['GT_sha256']
 for phase in ['train','selection']:
  assert c.sha(c.OUT/(phase+'_reject.pkl'))==lock[phase]
  with (c.OUT/(phase+'_reject.pkl')).open('rb') as h:rr=pickle.load(h)
  assert len(rr)==stats[phase+'_groups'];assert sum(int(r['known_negative'].sum()) for r in rr)==stats[phase+'_known_negative']>0
  for r in rr:
   assert r['scene'] in p['train_scenes'];assert (r['frame']<=p['train_boundaries'][r['scene']])==(phase=='train');assert r['fingerprint'] not in seen;seen.add(r['fingerprint']);assert not(r['protected']&r['exempt_positive']).any();assert np.array_equal(r['known_negative']|r['unknown'],r['protected']);assert (r['teacher_reward'][r['protected']]<=0).all()
   for i in np.flatnonzero(r['teacher_reject_rows']):
    if r['allowed'][i].any():assert max(r['teacher_reward'][i,r['allowed'][i]])<=0
   for i,g in enumerate(r['anchor_GT']):
    if g is None:assert (r['labels'][i]<0).all() and (r['edge_labels'][i]<0).all()
    for j,target in enumerate(r['target_GT']):
     for label in ['labels','edge_labels']:
      if r[label][i,j]>=0:assert g is not None and target is not None and int(r[label][i,j])==int(g==target)
   assert not(r['protected']&(r['edge_labels']==1)).any()
 targetlock=json.loads((c.OUT/'seed_target_lock.json').read_text())
 for entry in targetlock.values():
  assert c.sha(entry['path'])==entry['sha256']
  with open(entry['path'],'rb') as h:targetrows=pickle.load(h)
  for r in targetrows:
   assert (r['teacher_reward'][r['protected']]<=0).all() and not(r['protected']&(r['edge_labels']==1)).any()
 trained=[]
 for seed in p['seeds']:
  for arm in p['arms']:
   folder=c.OUT/'models'/arm/f's{seed}';s=json.loads((folder/'summary.json').read_text());assert c.sha(folder/'best.pt')==s['sha256'];assert s['epochs']==16 and s['updates']==2864 and s['executed_weights_changed'] and s['base_and_scalers_frozen'];assert all(v>0 for v in s['gradient_max'].values());assert s['best']['eligible'] and s['best']['known_flips']==0 and s['best']['flip_rate']<=.01;rr=read(folder/'epochs.csv');assert len(rr)==17;eligible=[r for r in rr if r['eligible']=='True'];assert abs(min(float(r['selection_objective']) for r in eligible)-s['best']['selection_objective'])<2e-6;assert s['best']['selection_objective']<=s['initial']['selection_objective']+1e-9;trained.append(s)
  a,b=[r for r in trained if r['seed']==seed];assert a['updates']==b['updates'] and a['old_groups_used']==b['old_groups_used'] and a['reject_groups_used']==b['reject_groups_used']
 runtime=json.loads((c.OUT/'replay_checks.json').read_text());assert len(runtime)==24 and all(r['weights_frozen'] for r in runtime);assert sum(r['archive_exact'] is True for r in runtime)==12;oracle=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(oracle)==24 and all(r['independent_exact']=='True' for r in oracle);assert all(json.loads((c.OUT/'loss_tests.json').read_text()).values());refs=json.loads((c.OUT/'reference_validation.json').read_text());assert len(refs)==6 and all(r['eligible'] for r in refs if r['arm']=='V66_frozen')
 for r in runtime:
  path=c.OUT/'tracking/validation_development_half/MOT17/trackers'/f"{r['arm']}_s{r['seed']}"/'data'/f"{r['scene']}.txt";assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256']
 links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:assert (c.OUT/link).is_file(),link
 result=dict(collection_replays=18,observer_parity_frames=16722,known_positive_exemptions_verified=True,unknowns_not_GT_negatives=True,teacher_negative_rewards_verified=True,own_seed_targets_and_pre_update_correction_verified=True,all6_training_runs_backpropagated=True,selected_new_preservation_models=sum(r['best_epoch']>0 for r in trained if r['arm']=='preserve_rejection'),all_selected_checkpoints_pass_rejection_constraints=True,all_base_scalers_models_sources_frozen=True,matched_training_orders_steps=True,no_V67_scenes_in_any_dataset=True,comparison_runs=24,V66_V69_archives_exact=12,independent_global_IDTP_checks=24,reference_rejection_comparisons=6,local_report_links_valid=len(links),reused_development_not_independent_test=True)
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

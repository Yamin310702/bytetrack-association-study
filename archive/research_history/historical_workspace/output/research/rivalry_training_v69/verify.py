import common as c
import json,pickle,csv,re,collections
import numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();stats=json.loads((c.OUT/'collection_stats.json').read_text());cc=json.loads((c.OUT/'collection_checks.json').read_text());assert len(cc)==18 and all(r['observer_plain_exact'] for r in cc);assert sum(r['frames'] for r in cc)==16722
 lock=json.loads((c.OUT/'collection_lock.json').read_text());fps=set()
 for phase in ['train','selection']:
  assert c.sha(c.OUT/(phase+'_groups.pkl'))==lock[phase]
  with (c.OUT/(phase+'_groups.pkl')).open('rb') as h:rr=pickle.load(h)
  assert len(rr)==stats[phase+'_groups'];assert sum(int(r['column_valid'].sum()) for r in rr)==stats[phase+'_rival_columns']>0
  for r in rr:
   assert r['scene'] in p['train_scenes'] and not any(s in str(r['scene']) for s in p['excluded_scenes']);assert (r['frame']<=p['train_boundaries'][r['scene']])==(phase=='train');assert r['fingerprint'] not in fps;fps.add(r['fingerprint']);assert r['pair'].shape[:2]==r['mask'].shape==r['labels'].shape==r['column_labels'].shape
   for i,g in enumerate(r['anchor_GT']):
    if g is None:assert (r['labels'][i]<0).all() and (r['column_labels'][i]<0).all()
    for j,target in enumerate(r['target_GT']):
     for name in ['labels','column_labels']:
      if r[name][i,j]>=0:assert g is not None and target is not None and int(r[name][i,j])==int(g==target)
   for j,target in enumerate(r['target_GT']):
    if target is None:assert (r['column_labels'][:,j]<0).all()
 trains=[]
 for seed in p['seeds']:
  for arm in p['arms']:
   folder=c.OUT/'models'/arm/f's{seed}';r=json.loads((folder/'summary.json').read_text());assert c.sha(folder/'best.pt')==r['sha256'];assert r['epochs']==16 and r['executed_weights_changed'] and r['base_and_scalers_frozen'];assert all(v>0 for v in r['gradient_max'].values());history=read(folder/'epochs.csv');assert len(history)==17;assert r['best']['selection_objective']<=r['initial']['selection_objective']+1e-9;assert abs(r['best']['selection_objective']-min(float(x['selection_objective']) for x in history))<2e-6;trains.append(r)
  a,b=[r for r in trains if r['seed']==seed];assert a['updates']==b['updates'] and a['new_group_draws_per_epoch']==b['new_group_draws_per_epoch'] and a['distinct_new_groups_used']==b['distinct_new_groups_used']
 replay=json.loads((c.OUT/'replay_checks.json').read_text());assert len(replay)==24 and all(r['weights_frozen'] for r in replay);assert sum(r['reference_archive_exact'] is True for r in replay)==12
 identity=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(identity)==24 and all(r['independent_exact']=='True' for r in identity)
 tests=json.loads((c.OUT/'loss_tests.json').read_text());assert all(tests.values());links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:assert (c.OUT/link).is_file(),link
 result=dict(collection_frames_with_observer_parity=16722,collection_replays=18,source_labels_and_unknown_masks_verified=True,training_groups=stats['train_groups'],training_rival_columns=stats['train_rival_columns'],all6_training_runs_backpropagated=True,head_gradients_nonzero=True,frozen_base_scalers_and_sources_unchanged=True,identical_training_orders_steps_between_arms=True,checkpoint_selection_validation_only=True,no_V67_sequences_in_any_dataset=True,comparison_tracking_runs=24,reference_outputs_byte_exact=12,independent_global_IDTP_checks=24,report_local_links_valid=len(links),comparison_is_reused_development_not_independent_test=True)
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

"""Post-run integrity checks. No additional fitting or external-data access."""
import common88 as a
import csv,json,pickle,collections
from pathlib import Path

def read(p):return list(csv.DictReader(p.open()))
def main():
 p=a.verify();rows=pickle.load((a.OUT/'examples.pkl').open('rb'));lock=json.loads((a.OUT/'data_lock.json').read_text());assert a.sha(a.OUT/'examples.pkl')==lock['sha256'];assert len(rows)==2416
 for r in rows:
  assert r['scene'] in p['scenes'] and r['frame']<=p['boundaries'][r['scene']]
  assert r['last_seen']<r['frame'] and all(f<r['frame'] for f in r['memory_frames'])
  assert r['phase']==('train' if r['frame']<=p['train_end'][r['scene']] else 'selection')
 summaries=[]
 for seed in p['seeds']:
  pair=[]
  for mode in p['modes']:
   folder=a.OUT/'models'/mode/f's{seed}';s=json.loads((folder/'summary.json').read_text());hh=read(folder/'epochs.csv');assert len(hh)==21 and s['epochs']==20 and s['optimizer_updates']==540;assert s['checkpoint_sha256']==a.sha(folder/'best.pt');best=min(hh[1:],key=lambda r:float(r['selection_objective']));assert int(best['epoch'])==s['selected_epoch'];g=s['identity_only_gradient_norms'];assert all(g[k]>0 for k in ['proj.','attention.','identity.','no_match.']);changes=s['parameter_L2_changes'];mc=[v for k,v in changes.items() if k.startswith('motion.')]
   if mode=='joint':assert g['motion.']>0 and all(v>0 for v in mc)
   else:assert g['motion.']==0 and all(v==0 for v in mc)
   pair.append(s);summaries.append(dict(method=f'{mode}_s{seed}',selected_epoch=s['selected_epoch'],parameters=s['parameters'],trainable_parameters=s['trainable_parameters'],internal_objective=s['selected_internal_metrics']['selection_objective'],epoch0_objective=s['epoch0']['selection_objective'],identity_to_motion_gradient=g['motion.'],motion_parameter_L2_sum=sum(mc),checkpoint_sha256=s['checkpoint_sha256']))
  assert pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256'] and pair[0]['batch_order_sha256']==pair[1]['batch_order_sha256']
 replay=json.loads((a.OUT/'replay_checks.json').read_text());assert len(replay)==3 and all(r['V82_archive_exact'] for r in replay)
 root=a.OUT/'tracking/validation';ident=read(root/'independent_identity.csv');assert len(ident)==21 and all(r['independent_exact']=='True' for r in ident)
 metrics=read(root/'metrics.csv');assert len(metrics)==28
 old={r['sequence']:r for r in read(a.b.OUT/'tracking/validation/metrics.csv') if r['variant']=='V82'}
 for r in metrics:
  if r['variant']=='V82':
   for k in ['FN','FP','IDSW','Frag','IDTP','IDFP','IDFN','IDF1','HOTA']:assert abs(float(r[k])-float(old[r['sequence']][k]))<1e-9
 ep=read(a.OUT/'occlusion_episodes.csv');counts=collections.Counter(r['method'] for r in ep);assert len(counts)==7 and set(counts.values())=={102}
 for r in ep:
  if r['safe_same']=='True':assert r['old_ID']==r['new_ID'] and r['old_ID_handoff']=='False' and r['old_ID']!=''
 a.write(a.OUT/'training_verification.csv',summaries)
 a.save(a.OUT/'verification.json',dict(passed=True,plan_hash_verified=True,data_hash_verified=True,examples=2416,prefix_only_and_causal_memory=True,train_groups=sum(r['phase']=='train' for r in rows),selection_groups=sum(r['phase']=='selection' for r in rows),six_full_20_epoch_training_runs=True,paired_initialization_and_minibatches_exact=True,all_selected_by_internal_objective_only=True,identity_only_gradient_reaches_all_joint_branches=True,frozen_motion_control_unchanged=True,V82_archive_exact_scenes=3,independent_global_IDTP_checks=21,GT_episodes_per_arm=102,methods=7,no_DanceTrack_inputs=True,excluded=p['excluded'],development_results_only=True))
 print('V88 POST-RUN INTEGRITY PASSED',flush=True)
if __name__=='__main__':main()

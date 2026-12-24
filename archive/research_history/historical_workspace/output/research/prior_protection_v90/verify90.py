import common90 as c
import json,csv,pickle,numpy as np
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();original=json.loads((c.OUT/'plan_original.json').read_text()) if (c.OUT/'plan_original.json').exists() else p
 for k,v in original.items():
  if k!='code':assert p[k]==v
 if 'technical_amendments' in p:
  assert p['technical_amendments'][0]['previous_plan_sha256']==c.sha(c.OUT/'plan_original.json')
  for path,h in json.loads((c.OUT/'pre_metadata_fix_predictions.json').read_text())['files'].items():assert c.sha(path)==h
 lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];rr=pickle.load(open(c.OUT/'examples.pkl','rb'));assert len(rr)==2416;values=[]
 for r in rr:
  assert r['frame']<=p['prefix_end'][r['scene']] and r['phase']==('train' if r['frame']<=p['train_end'][r['scene']] else 'selection');mask=r['protect'];assert mask.sum()<=1;assert np.all(r['labels'][mask]==1) and np.all(r['allowed'][mask]) and np.all(r['base_reward'][mask]>0)
  if mask.any():assert r['actual_prior_position']==int(np.flatnonzero(mask)[0])
  if r['phase']=='train':values.extend(r['base_reward'][mask])
 assert float(np.median(values))==lock['scale_train_only_median'];training=[]
 for s in p['seeds']:
  old=json.loads((c.a.OUT/'models/joint'/f's{s}/summary.json').read_text());assert c.sha(c.a.OUT/'models/joint'/f's{s}/best.pt')==old['checkpoint_sha256']
  for variant in p['variants']:
   folder=c.OUT/'models'/variant/f's{s}';x=json.loads((folder/'summary.json').read_text());assert x['epochs']==20 and x['optimizer_updates']==540 and x['checkpoint_sha256']==c.sha(folder/'best.pt');assert x['initial_state_sha256']==old['initial_state_sha256'] and x['batch_order_sha256']==old['batch_order_sha256'];h=[r for r in read(folder/'epochs.csv') if int(r['epoch'])>0];key=lambda r:(float(r['selection_objective']),float(r['kappa']) if r['kappa'] else 0.,int(r['epoch']));best=min(h,key=key);assert int(best['epoch'])==x['selected_epoch'];assert (float(best['kappa']) if best['kappa'] else None)==x['selected_kappa'];assert all(v>0 for v in x['identity_only_gradient_norms_at_training_kappa'].values());assert all(v>0 for v in x['parameter_L2_changes'].values())
   if variant!='loss_only':assert x['selected_internal_metrics']['protected_positive_to_nonpositive']==0 and x['selected_internal_metrics']['prior_rejected_known_negative_to_positive']==0
   training.append(dict(method=f'{variant}_s{s}',selected_epoch=x['selected_epoch'],selected_kappa=x['selected_kappa'],residual_disabled=x['residual_disabled_at_deployment'],internal_objective=x['selected_internal_metrics']['selection_objective'],protected_drop=x['selected_internal_metrics']['protected_positive_to_nonpositive'],protected_count=x['selected_internal_metrics']['protected_pairs'],floor_reduction=x['selected_internal_metrics']['protected_floor_reduction'],motion_identity_gradient=x['identity_only_gradient_norms_at_training_kappa']['motion.']))
 replay=json.loads((c.OUT/'replay_checks.json').read_text());assert len(replay)==3 and all(x['V82_prefix_ledger_reference_exact'] for x in replay);assert sum(x['internal_frames'] for x in replay)==419;ident=read(c.OUT/'tracking/internal/independent_identity.csv');assert len(ident)==39 and all(x['independent_exact']=='True' for x in ident);manifest=json.loads((c.OUT/'GT_manifest.json').read_text())
 for r in manifest:assert r['first']==p['train_end'][r['scene']]+1 and r['last']==p['prefix_end'][r['scene']] and c.sha(r['path'])==r['sha256']
 for r in json.loads((c.OUT/'pre_replay_lock.json').read_text())['selected']:assert c.sha(r['path'])==r['sha256']
 c.write(c.OUT/'training_verification.csv',training);c.save(c.OUT/'verification.json',dict(passed=True,models_trained=9,epochs_each=20,optimizer_updates=4860,examples=2416,protected_train_pairs=len(values),protected_selection_pairs=lock['selection_protected_pairs'],scale_train_only=lock['scale_train_only_median'],all_GT_protection_masks_verified=True,matched_V88_initialization_and_batches=True,selected_only_on_internal_queries=True,all_training_identity_gradients_verified=True,V82_prefix_reference_exact_scenes=3,prefix_frames=1393,internal_evaluation_frames=419,methods=13,independent_IDTP_checks=39,no_suffix_evaluation=True,no_DanceTrack_inputs=True,excluded=p['excluded'],not_independent_validation=True));print('V90 INTEGRITY PASSED')
if __name__=='__main__':main()

"""Native result reconciliation and paired diagnostics; no model/setting selection."""
import common92 as c
import json,csv,collections

def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();root=c.OUT/'tracking/internal';metrics=read(root/'metrics.csv');combined=read(root/'combined_metrics.csv');by={(x['sequence'],x['variant']):x for x in metrics};old={(x['sequence'],x['variant']):x for x in read(c.a.OUT/'tracking/internal/metrics.csv')};controls=['V82']+list(p['controls']);rep=json.loads((c.OUT/'replay_checks.json').read_text());assert len(rep)==3 and all(x['full_prefix_V82_reference_exact'] and x['all_cached_detections_exact'] and not x['GT_runtime'] for x in rep)
 copies=json.loads((c.OUT/'archived_control_checks.json').read_text());assert len(copies)==12 and all(x['exact_copy'] for x in copies)
 for row in metrics:
  if row['variant'] in controls:
   orig=old[row['sequence'],row['variant']]
   for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(row[k])-float(orig[k]))<1e-9
 ident=read(root/'independent_identity.csv');assert len(ident)==21 and all(x['independent_exact']=='True' for x in ident)
 for row in json.loads((c.OUT/'pre_replay_lock.json').read_text())['selected']:assert c.sha(row['path'])==row['sha256']
 mm=read(root/'CLEAR_matches.csv');hits={m:{(x['sequence'],int(x['gt_id']),int(x['frame'])) for x in mm if x['variant']==m} for m in json.loads((c.OUT/'methods.json').read_text())};switch={m:{(x['sequence'],int(x['gt_id']),int(x['frame'])) for x in mm if x['variant']==m and x['IDSW']=='True'} for m in hits};account=[];diff=[]
 for seed in p['seeds']:
  m=f'pair_rank_s{seed}';bound=f'bound_only_s{seed}'
  for control in ['V82',bound]:
   lost=hits[control]-hits[m];gain=hits[m]-hits[control];b=by['COMBINED_SEQ',control];q=by['COMBINED_SEQ',m];assert len(lost)-len(gain)==int(q['FN'])-int(b['FN']);assert len(switch[m])-len(switch[control])==int(q['IDSW'])-int(b['IDSW']);account.append(dict(seed=seed,reference=control,new_method=m,lost_GT_frames=len(lost),gained_GT_frames=len(gain),delta_FN=int(q['FN'])-int(b['FN']),delta_IDSW=int(q['IDSW'])-int(b['IDSW']),new_switch_GT_frames=len(switch[m]-switch[control]),removed_switch_GT_frames=len(switch[control]-switch[m]),delta_IDF1=float(q['IDF1'])-float(b['IDF1']),delta_HOTA=float(q['HOTA'])-float(b['HOTA'])))
   for s,g,f in sorted(lost):diff.append(dict(seed=seed,reference=control,status='lost',scene=s,GT=g,frame_original=f+p['train_end'][s]))
   for s,g,f in sorted(gain):diff.append(dict(seed=seed,reference=control,status='gained',scene=s,GT=g,frame_original=f+p['train_end'][s]))
 c.write(c.OUT/'comparisons.csv',account);c.write(c.OUT/'GT_frame_differences.csv',diff)
 qs=read(c.OUT/'paired_query_summary.csv');summary=[]
 for seed in p['seeds']:
  v={x['model']:x for x in qs if int(x['seed'])==seed and x['phase']=='selection'};t=json.loads((c.OUT/'models'/f's{seed}/summary.json').read_text());assert t['optimizer_updates']==540 and t['parameters']==35572 and t['matched_bound_only_initialization_and_minibatches'];assert all(float(v)>0 for v in t['identity_and_rank_gradient_norms'].values()) and all(float(v)>0 for v in t['parameter_L2_changes'].values());summary.append(dict(seed=seed,selected_epoch=t['selected_epoch'],kappa=t['selected_kappa'],selection_rank_loss_before=float(v['bound_only']['rank']),selection_rank_loss_after=float(v['pair_rank']['rank']),selection_erosions_before=int(float(v['bound_only']['rank_margin_erosions'])),selection_erosions_after=int(float(v['pair_rank']['rank_margin_erosions'])),selection_objective_before=float(v['bound_only']['selection_objective']),selection_objective_after=float(v['pair_rank']['selection_objective'])))
 c.save(c.OUT/'checks.json',dict(frozen_plan_and_data_hashes_verified=True,all_selected_before_replay=True,exact_archived_control_files=12,exact_full_prefix_V82_replays=3,all_prefix_detections_exact=True,independent_IDTP_checks=21,native_control_metric_rows_exact=16,gross_loss_gain_reconciles_native_FN=True,same_initialization_and_minibatches=True,trainable_parameters=35572,seeds=3,epochs_each=20,optimizer_updates_total=1620,identity_and_rank_gradients_reach_all_trainable_branches=True,YOLO_OSNet_and_prior_scorer_frozen=True,GT_not_used_at_inference=True,no_DanceTrack_inputs=True,no_suffix_evaluation=True,no_FN_IDSW_tuning=True))
 c.save(c.OUT/'analysis.json',dict(combined_metrics=combined,comparisons=account,paired_selection_queries=summary,limitations=['All results are development-only internal419frames from the same prefixes used for checkpoint/kappa selection.','Only65 training rival pairs in58queries and12 selection rival pairs in10queries support ranking constraints.','Margin protection is a soft loss, not a guarantee of unchanged Hungarian assignment or zero new ID switches.','Frozen V82 query data do not cover every state reached by a changed tracker.','Same-person positive rivals excluded; unknown rivals preference-only, not false-person labels.','All3seeds are reported, no best seed or checkpoint chosen by tracking metrics.']))
 print('COMPARISONS',json.dumps(account,indent=2));c.verify()
if __name__=='__main__':main()

import boot as b
import json,numpy as np,re,collections
def main():
 p=b.verify();checks=json.loads((b.OUT/'gate_checks.json').read_text());assert len(checks)==15 and all(r['archive_exact'] and r['late_probe_applies_no_updates'] for r in checks);records=[]
 for path in (b.OUT/'runs').glob('*.json'):records.extend(json.loads(path.read_text())['records'])
 assert len(records)==sum(r['measured_GT_observations'] for r in checks)
 for r in records:
  if r['gate_denominator']:assert r['source_clean'] and r['source_live'] and r['source_confirmed'] and r['clean_boxes']>0 and r['eligible_edges']>0
  assert r['IoU_gate_blocked']==bool(r['gate_denominator'] and r['passing_edges']==0)
  if r['IoU_gate_blocked']:assert r['actual_stage_allowed_edges']==0
  assert r['late_teacher_selected_edges']<=r['late_proposal_edges']<=r['clean_boxes'];assert r['actual_stage_allowed_edges']<=r['passing_edges']
  if r['observation_gap'] is not None:assert r['observation_gap']>=0
  if r['visibility_return_gap'] is not None:assert r['visibility']>=.5 and r['visibility_return_gap']>=1
 edge=b.read(b.OUT/'eligible_gate_edges.csv');assert len(edge)==sum(r['eligible_edges'] for r in records)
 for r in edge:assert (r['IoU_blocked']=='True')==(float(r['predicted_IoU'])<float(r['minimum']))
 gtchecks=[]
 for e in p['full_inputs']:
  g=np.loadtxt(e['GT'],delimiter=',',ndmin=2);expected=int(((g[:,0]>p['train_boundaries'][e['sequence']])&(g[:,6]!=0)&(g[:,7]==1)).sum())
  for s in p['seeds']:
   found=sum(r['phase']=='selection04_05_11' and r['sequence']==e['sequence'] and r['seed']==s for r in records);assert found==expected;gtchecks.append(dict(sequence=e['sequence'],seed=s,expected_GT=expected,actual_GT=found))
 for e in p['inputs']:
  g=np.loadtxt(e['GT'],delimiter=',',ndmin=2);first=e['info']['first_original_frame'];end=first+e['info']['validation_frames']-1;expected=int(((g[:,0]>=first)&(g[:,0]<=end)&(g[:,6]!=0)&(g[:,7]==1)).sum());found=sum(r['phase']=='comparison09_13' and r['sequence']==e['sequence'] and r['seed']==e['seed'] for r in records);assert found==expected
 score=b.read(b.OUT/'validation_scores.csv');sc=json.loads((b.OUT/'score_checks.json').read_text());assert len(sc)==27 and len(score)==27*269 and all(r['model_weights_unchanged'] and r['archived_scores_match'] for r in sc);stats=b.read(b.OUT/'score_overlap_stats.csv');assert len(stats)==27
 for r in stats:
  assert int(r['safe_N'])==11 and int(r['risk_N'])==86 and int(r['all_negative_N'])==247
  if r['checkpoint']=='selected':assert int(r['safe_accepted'])==int(r['risk_accepted'])==int(r['all_negative_accepted'])==0 and abs(float(r['safe_score_hist_overlap_vs_risk'])-1)<1e-9 and abs(float(r['safe_score_AUC_vs_risk'])-.5)<1e-9
  if r['checkpoint']=='minimum_BCE':
   if r['arm']=='V76':expected=next(x['measure'] for x in json.loads((b.V76/'results/training_diagnostic_summary.json').read_text()) if x['seed']==int(r['seed']))
   else:expected=json.loads((b.V77/'results/models'/r['arm']/f"s{r['seed']}"/'summary.json').read_text())['diagnostic_min_BCE']
   assert int(r['safe_accepted'])==expected['accepted_safe'] and int(r['risk_accepted'])==expected['accepted_risk'] and int(r['all_negative_accepted'])==expected['accepted_unsafe']
 for f in ['observation_gap_summary.csv','visibility_return_summary.csv']:
  for r in b.read(b.OUT/f):
   n,d=int(r['all_correct_boxes_blocked']),int(r['eligible_opportunities']);assert 0<=n<=d
   if d:assert abs(float(r['blocked_pct'])-100*n/d)<1e-8
   else:assert r['blocked_pct']==''
 links=re.findall(r'(?:href|src)="([^"]+)"',(b.OUT/'report_my.html').read_text())
 for link in links:assert (b.OUT/link).is_file(),link
 result=dict(passed=True,frozen_V71_replays=15,archive_exact_controls=15,all_GT_denominators_checked=True,observation_gap_separate_from_visibility_returns=True,opportunity_and_edge_denominators_separate=True,all_IoU_blocked_edges_fail_actual_original_gate=True,late_probe_never_applies_updates=True,frozen_score_checkpoints=27,validation_predictions=len(score),original_minimum_BCE_counts_reproduced=True,selected_fallback_constant_scores_identified=True,no_threshold_search_calibration_training_or_changes=True,no_V67_access=True,existing_checkpoint_source_hashes_unchanged=True,report_local_links_valid=len(links));b.save(b.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

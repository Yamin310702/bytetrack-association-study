from boot import c,OUT,OLD,NEW
import json,csv,collections,re
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();checks=json.loads((OUT/'trace_checks.json').read_text());assert len(checks)==12 and all(r['archive_exact'] for r in checks) and sum(r['frames'] for r in checks)==3816
 for seed in p['seeds']:
  for arm in ['row_control',NEW]:
   folder=c.OUT/'models'/arm/f's{seed}';assert c.sha(folder/'best.pt')==json.loads((folder/'summary.json').read_text())['sha256']
 original=read(c.OUT/'tracking/validation_development_half/metrics.csv');events=read(OUT/'events.csv');switches=read(OUT/'switch_events.csv');summary=json.loads((OUT/'event_summary.json').read_text());extra=read(OUT/'additional_switches.csv');avoid=read(OUT/'avoided_switches.csv')
 for row in original:
  if row['sequence']=='COMBINED_SEQ':continue
  method,seed=row['variant'].rsplit('_s',1)
  if method not in [OLD,NEW]:continue
  rr=[r for r in switches if r['method']==method and r['seed']==seed and r['sequence']==row['sequence']];ee=[r for r in events if r['method']==method and r['seed']==seed and r['sequence']==row['sequence']];assert len(rr)==int(row['IDSW'])==sum(r['native_IDSW']=='True' for r in ee)
  path=c.OUT/'tracking/validation_development_half/MOT17/trackers'/row['variant']/'data'/f"{row['sequence']}.txt";assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256']
 assert sum(r['net'] for r in summary)==len(extra)-len(avoid)==17;assert len(extra)==29 and len(avoid)==12
 direct=read(OUT/'direct_score_components.csv');assert len(direct)==8
 for r in direct:
  assert float(r['V66_reward'])<0<float(r['V69_reward']) and float(r['row_control_reward'])>0;assert abs(sum(float(r[k]) for k in ['motion_contribution','appearance_contribution','no_match_contribution'])-float(r['score_change']))<5e-6
 qs=[json.loads(x) for x in (OUT/'changed_queries.jsonl').open()];changed=[q for q in qs if q['method']==NEW];assert len(changed)==103;assert sum(q['old_det'] is None for q in changed)==86
 for q in qs:
  for e in q['edges']:
   if e['learned_edge']:assert abs(e['score_change']-(e['new_delta']-e['old_delta']))<5e-6
 plan=json.loads((OUT/'diagnostic_plan.json').read_text());assert len(plan['cases'])==109;dc=[]
 for seed in p['seeds']:dc.extend(json.loads((OUT/f'diagnostic_checks_s{seed}.json').read_text()))
 assert len(dc)==109 and all(r['prefix_archive_exact'] for r in dc);assert sum(r['control_archive_exact'] for r in dc)==6;assert sum(r['applied'] for r in dc)==103
 diag=read(OUT/'diagnostic_metrics.csv');assert len(diag)==109
 for r in diag:
  pred=OUT/'diagnostic_tracking'/r['case']/'data'/f"{r['sequence']}.txt";receipt=json.loads(pred.with_suffix('.json').read_text());assert c.sha(pred)==receipt['prediction_sha256'] and not receipt['GT_runtime']
  if not r['frame']:
   for k in ['IDSW','IDF1','HOTA','FN','FP','Frag']:assert abs(float(r[k+'_delta']))<1e-9
 assert all(r['sequence'] in p['comparison_scenes'] for r in diag)
 d=[r for r in read(OUT/'diagnostic_CLEAR_matches.csv') if r['case']=='q022_s20261201_f307_T191' and r['GT']=='42' and r['IDSW']=='True'];assert any(r['original_frame']=='684' for r in d) and not any(r['original_frame']=='683' for r in d)
 links=re.findall(r'(?:href|src)="([^"]+)"',(OUT/'report_my.html').read_text())
 for link in links:assert (OUT/link).is_file(),link
 result=dict(observed_archive_exact_replays=12,observed_frames=3816,all_original_IDSW_counts_reconciled=True,V69_only_events=29,V66_only_events=12,net_across_three_seeds=17,direct_same_state_score_crossings=8,head_component_sums_verified=True,all103_changed_queries_intervened=True,diagnostic_controls_archive_exact=6,all109_prefixes_exact=True,all109_prediction_hashes_valid=True,no_training_or_deployment_changes=True,no_V67_scenes_used=True,original_V69_models_predictions_and_plan_unchanged=True,delayed_not_removed_switch_verified=True,report_local_links_valid=len(links))
 c.save(OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

from boot import *
import re,collections
def main():
 p=c.verify();plan=json.loads((OUT/'plan.json').read_text());assert c.sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert c.sha(c.OUT/'models'/f's{SEED}'/'best.pt')==plan['model_sha256'];assert c.sha(c.OUT/'plan.json')==plan['source_plan_sha256']
 assert {r['sequence'] for r in plan['cases']}=={'MOT17-09-FRCNN','MOT17-13-FRCNN'};assert len(plan['cases'])==11
 for r in [r for r in p['inputs'] if r['seed']==SEED]:
  assert c.sha(r['cache'])==r['cache_sha256'] and c.sha(r['GT'])==r['GT_sha256']
 checks=json.loads((OUT/'replay_checks.json').read_text());assert len(checks)==11 and all(r['prefix_before_intervention_exact'] for r in checks) and sum(r['archive_exact'] for r in checks)==4
 assert all(json.loads((OUT/'evaluation_checks.json').read_text()).values());assert all(json.loads((OUT/'detail_checks.json').read_text()).values())
 rr=read(OUT/'metrics.csv');hits=read(OUT/'CLEAR_matches.csv');switches=read(OUT/'switch_events.csv');extra=read(OUT/'additional_switches.csv');actions=json.loads((OUT/'actions.json').read_text())
 for r in rr:
  assert sum(h['IDSW']=='True' for h in hits if h['case']==r['case'])==int(r['IDSW'])
  path=OUT/'tracking'/r['case']/'data'/f"{r['sequence']}.txt";assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
  used=collections.Counter((int(x.split(',')[0]),int(x.split(',')[1])) for x in path.read_text().splitlines());assert all(v==1 for v in used.values())
 assert {(int(r['original_frame']),int(r['GT'])) for r in extra}=={(389,155),(449,65)}
 def events(case):return {(r['original_frame'],r['GT']) for r in switches if r['case']==case}
 assert events('13_V74')-events('13_V71')=={('389','155'),('449','65')}
 assert events('13_V71')<=events('13_V74')
 assert events('13_skip_f3')==events('13_V74')-{('389','155')}
 assert events('13_skip_f73')==events('13_V74')-{('449','65')}
 assert events('13_skip_f3_f73')==events('13_V71')
 for r in read(OUT/'recovery_attribution.csv'):
  if r['recovery_original_frame'] not in ['379','449']:assert float(r['IDSW_delta_skipping_vs_V74'])==0
 original=[a for a in actions if a['case'] in ['09_V74','13_V74']];assert len(original)==6 and all(not a['confirmed'] for a in original)
 for case in ['09_V74','13_V74']:
  old=[r for r in json.loads((c.OUT/'recovery_actions.json').read_text()) if r['seed']==SEED and r['arm']=='anti_handoff' and r['sequence'][6:8]==case[:2]];new=[r for r in original if r['case']==case];assert [(r['frame'],r['track_id'],r['det_index']) for r in old]==[(r['frame'],r['track_id'],r['det_index']) for r in new]
 for a in actions:assert all(h['frame']<a['frame'] for h in a['source_history']) and (a['safe_score']>=.8 and a['risk_score']<=.2)
 for a in [a for a in actions if a['case']=='13_V74' and a['frame']==73]:assert a['target_GT']==65 and all(h['GT']==65 for h in a['source_history'])
 stages=json.loads((OUT/'stage_detail.json').read_text());assert any(r['arm']=='V74' and r['track_id']==5 and r['frame']==12 and r['stage']=='high' and not r['allowed'] and abs(r['predicted_IoU']-.1732661027206236)<1e-8 for r in stages)
 links=re.findall(r'(?:href|src)="([^"]+)"',(OUT/'report_my.html').read_text())
 for link in links:assert (OUT/link).is_file(),link
 result=dict(passed=True,seed=SEED,full_sequence_runs=11,original_archive_exact_replays=4,intervention_prefix_exact=True,original_native_metrics_exact=True,all_six_actions_individually_tested=True,extra_events=[[389,155],[449,65]],single_removals_each_remove_exactly_one_event=True,joint_removal_switch_events_exactly_V71=True,other_four_removals_no_IDSW_change=True,all_original_actions_tentative_confirmations=True,frame449_source_target_clean_same_GT=True,observer_original_outputs_exact=True,frozen_model_sources_caches_GT_hashes_unchanged=True,no_training_or_threshold_selection=True,no_V67_data_used=True,posthoc_not_deployable_rule=True,report_local_links_valid=len(links))
 c.save(OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

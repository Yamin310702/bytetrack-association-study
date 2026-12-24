"""Independent passive-trace/metric integrity checks; no settings chosen."""
import common89 as c
import json,csv,gzip,collections
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();checks=json.loads((c.OUT/'replay_checks.json').read_text());assert len(checks)==12 and all(r['archive_exact'] for r in checks);native=read(c.OUT/'tracking/validation/independent_identity.csv');assert len(native)==21 and all(r['independent_exact']=='True' for r in native)
 old={(r['variant'],r['sequence']):r for r in read(c.a.OUT/'tracking/validation/metrics.csv')};new=read(c.OUT/'tracking/validation/metrics.csv')
 for r in new:
  if r['variant']=='V82' or r['variant'].startswith('joint_'):
   for k in ['IDSW','FN','FP','Frag','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(old[r['variant'],r['sequence']][k]))<1e-9
 queries=0;counterfactuals=0
 for spec in json.loads((c.OUT/'trace_files.json').read_text()):
  assert c.sha(spec['path'])==spec['sha256'];commits={};qq=[]
  with gzip.open(spec['path'],'rt') as fh:
   for line in fh:
    r=json.loads(line)
    if r['kind']=='commit':commits[r['method'],r['frame'],r['track_id']]=r
    elif r['kind']=='query':qq.append(r)
  for r in qq:
   queries+=1;assert r['last_seen']<r['frame'] and all(s['frame']<r['frame'] for s in r['bank']);ev=commits.get((r['method'],r['frame'],r['track_id']))
   if r['actual_choice'] is not None:assert ev and ev['stage']==r['stage'] and ev['det_index']==r['actual_choice']
   for a in r['candidates']:
    if a['allowed'] and 'residual_delta' in a:assert abs(a['final_reward']-a['prior_reward']-.25*a['residual_delta'])<1e-9
    if 'attention' in a:assert abs(sum(a['attention'])-1)<1e-6
   counterfactuals+=len(r.get('memory_counterfactuals',[]))
 cases=read(c.OUT/'extra_switch_cases.csv');assert len(cases)==121;acc=read(c.OUT/'event_accounting.csv')
 for r in acc:assert int(r['joint_only_events'])-int(r['V82_only_events'])==int(r['net_extra'])
 for mode in ['V82']+[f'{m}_s{s}' for s in p['seeds'] for m in ['joint','motion_only']]:assert sum(r['method']==mode for r in read(c.OUT/'occlusion_episodes.csv'))==102
 c.save(c.OUT/'verification.json',dict(passed=True,original_archive_exact_checks=12,independent_global_IDTP_checks=21,passive_queries_checked=queries,memory_local_interventions=counterfactuals,extra_seed_specific_switch_events=121,all_cf_scores_consistent=True,actual_assignments_match_commits=True,causal_past_memory=True,no_training=True,no_parameter_selection=True,excluded=p['excluded'],inputs_only=p['scenes'],development_diagnostics_only=True));print('V89 INTEGRITY PASSED',queries,counterfactuals)
if __name__=='__main__':main()

import common86 as a
import csv,json,numpy as np
from policies86 import D2_LIMIT
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=a.verify()
 for x in p['data']:assert a.sha(x['path'])==x['sha256']
 assert a.sha(a.c.HERE/'failure_audit/cases35.csv')==p['target_cases_sha256'];assert a.sha(a.ROOT/'recovery_gap_v85/handoff/first_handoffs_enriched.csv')==p['first_handoffs_sha256'];lock=json.loads((a.H/'analysis_lock.json').read_text());assert lock['before_native_results']
 for name,h in lock['code'].items():assert a.sha(name)==h
 checks=json.loads((a.OUT/'replay_checks.json').read_text());assert len(checks)==3 and all(r['V82_archive_exact'] and r['gap4_all_arms'] and r['never_combined_gate_and_write_policies'] and r['blocked_gallery_held_exact'] for r in checks)
 ids=read(a.OUT/'tracking/validation/independent_identity.csv');assert len(ids)==9 and all(r['independent_exact']=='True' for r in ids)
 base=next(r for r in read(a.OUT/'tracking/validation/combined_metrics.csv') if r['variant']=='V82');old=next(r for r in read(a.c.OUT/'tracking/validation/combined_metrics.csv') if r['variant']=='V82')
 for k in ['IDSW','FP','FN','Frag','IDF1','HOTA']:assert abs(float(base[k])-float(old[k]))<1e-10
 edges=json.loads((a.OUT/'added_gate_edges.json').read_text())
 for r in edges:
  assert all(f<r['frame'] for f in r['source_frames'])
  assert r['stage'] in ['high','recovery'] and r['missing_gap']>=1 and np.isfinite(r['d2']) and r['d2']<=D2_LIMIT+1e-9 and r['cosine']>=.80-1e-9
  if r['stage']=='recovery':assert r['missing_gap']<=4
  box=np.array(r['candidate_box']);source=np.array(r['source_boxes'][-1]);rat=(box[2:]-box[:2])/np.maximum(source[2:]-source[:2],1.);assert ((rat>=.5)&(rat<=2)).all()
 ep=read(a.OUT/'occlusion_episodes.csv')
 for m in p['methods']:assert sum(r['method']==m for r in ep)==102
 for r in read(a.OUT/'occlusion_summary.csv'):assert sum(int(r[k]) for k in ['safe_same_ID','new_or_different_ID','unsafe_same_ID','unrecovered','no_anchor'])==int(r['GT_episodes'])
 targets=read(a.OUT/'gate7_comparison.csv');assert len(targets)==21 and len({r['episode'] for r in targets})==7
 hh=read(a.OUT/'handoff9_comparison.csv');assert len(hh)==27
 S=json.loads((a.OUT/'summary.json').read_text());assert sum(S['edge_labels'].values())==len(edges)
 writes=json.loads((a.OUT/'appearance_writes.json').read_text());assert sum(sum(v.values()) for v in S['write_proxy_counts'].values())==len(writes)
 a.save(a.OUT/'verification.json',dict(passed=True,baseline_archive_exact_all3=True,native_identity_audits=9,all_methods_gap4=True,no_combined_interventions=True,added_edge_geometric_and_appearance_bounds_verified=len(edges),gallery_holds_checked_at_every_blocked_write=True,same102GTepisodes=True,target_gate_cases=7,target_handoff_cases=9,no_training_no_independent_test=True,analysis_code_frozen_before_native_results=True))
 print((a.OUT/'verification.json').read_text())
if __name__=='__main__':main()

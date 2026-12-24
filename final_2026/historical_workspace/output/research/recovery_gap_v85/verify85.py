import common85 as a
import csv,json
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=a.verify();checks=json.loads((a.OUT/'replay_checks.json').read_text());assert len(checks)==3 and all(r['V82_archive_exact'] for r in checks);ids=read(a.OUT/'tracking/validation/independent_identity.csv');assert len(ids)==6 and all(r['independent_exact']=='True' for r in ids)
 old=next(r for r in read(a.c.OUT/'tracking/validation/combined_metrics.csv') if r['variant']=='V82');new=next(r for r in read(a.OUT/'tracking/validation/combined_metrics.csv') if r['variant']=='V82')
 for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(float(old[k])-float(new[k]))<1e-10
 actions=read(a.OUT/'recovery_actions.csv');assert all(1<=int(r['missing_gap'])<=p['max_low_gaps'][r['method']] for r in actions)
 eps=read(a.OUT/'occlusion_episodes.csv');assert sum(r['method']=='V82' for r in eps)==102 and sum(r['method']=='gap16' for r in eps)==102
 for r in read(a.OUT/'occlusion_summary.csv'):
  assert sum(int(r[k]) for k in ['safe_same_ID','new_or_different_ID','unsafe_same_ID','unrecovered','no_anchor'])==int(r['GT_episodes'])
 native=a.sha(a.OUT/'decision_lock.json');assert native==json.loads((a.OUT/'decision_lock_hash.json').read_text())['sha256']
 hand=json.loads((a.H/'handoff/checks.json').read_text());assert len(hand['checks'])==3 and all(r['V82_archive_exact'] for r in hand['checks'])
 a.save(a.OUT/'verification.json',dict(passed=True,only_gap_limit_changed=True,baseline_exact_all3scenes=True,native_independent_identity_audits=len(ids),same102GTepisodes=True,recovery_actions_within_config_limits=True,extended_gap_actions=sum(r['method']=='gap16' and int(r['missing_gap'])>4 for r in actions),first_handoff_audit_exact_all3=True,decision_frozen_before_external=True))
 print((a.OUT/'verification.json').read_text())
if __name__=='__main__':main()

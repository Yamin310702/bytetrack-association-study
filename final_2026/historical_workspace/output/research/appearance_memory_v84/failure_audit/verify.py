import sys,json,csv,collections
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent));import bootstrap84 as c
read=lambda p:list(csv.DictReader(p.open()))
def main():
 c.verify();s=json.loads((H/'summary.json').read_text());rows=read(H/'cases35.csv');frames=read(H/'return_frames.csv');edges=read(H/'correct_candidate_edges.csv');assert len(rows)==35 and len({r['episode'] for r in rows})==35;assert len(frames)==175
 assert len(s['checks'])==3 and all(r['V82_archive_byte_exact'] for r in s['checks'])
 for r in rows:
  ff=[f for f in frames if f['episode']==r['episode']];assert len(ff)==5;assert sorted(int(f['frame']) for f in ff)==list(range(int(r['return_frame']),int(r['return_frame'])+5));assert sum(int(f['unique_correct_detections'])>0 for f in ff)==int(r['frames_with_unique_correct_detection'])
  assert 0<=int(r['frames_with_unique_correct_detection'])<=int(r['frames_with_covered_detection'])<=5
  ee=[e for e in edges if e['episode']==r['episode'] and e['unique_owner']==r['GT']];assert len(ee)==int(r['correct_stage_edges']);assert sum(e['allowed']=='True' for e in ee)==int(r['correct_allowed_edges'])
  if r['primary_category']=='no_cached_detection':assert int(r['frames_with_covered_detection'])==0
  if r['primary_category']=='learned_no_match_reward':assert int(r['correct_allowed_edges'])>0 and int(r['positive_correct_edges'])==0
  if r['primary_category']=='IoU_gate_rejection':assert int(r['correct_stage_edges'])>0 and int(r['correct_allowed_edges'])==0
 assert dict(collections.Counter(r['primary_category'] for r in rows))==s['counts']
 static=json.loads((H/'static_coverage_check.json').read_text())
 assert {r['episode']:int(r['frames_with_covered_detection']) for r in rows}=={r['episode']:r['covered_frames'] for r in static}
 hand=read(H/'handoff_pairs.csv');assert len(hand)==s['counts'].get('old_ID_handoff',0)
 assert all(r['intended_GT']!=r['wrong_GT'] for r in hand)
 episodes=read(c.OUT/'occlusion_episodes.csv');lookup={(r['method'],r['episode']):r for r in episodes};comparison=[]
 for seed in c.verify()['branch_seeds']:
  method=f'memory8_s{seed}';comparison.append(dict(method=method,original_V82_failure_cohort=35,rescued=sum(lookup[method,r['episode']]['safe_same']=='True' for r in rows),still_failed=sum(lookup[method,r['episode']]['safe_same']=='False' for r in rows),new_regressions_outside_failure_cohort=sum(r['method']=='V82' and r['safe_same']=='True' and lookup[method,r['episode']]['safe_same']=='False' for r in episodes)))
 c.write(H/'memory_comparison_on_35.csv',comparison)
 c.save(H/'verification.json',dict(passed=True,cases=35,return_frame_records=175,all_three_V82_replays_byte_exact=True,counts_reconciled=True,source_plan_sha256=c.sha(c.OUT/'plan.json'),audit_code_sha256=c.sha(H/'audit.py'),source_episode_csv_sha256=c.sha(c.OUT/'occlusion_episodes.csv'),comparison=comparison,no_new_training=True));print(json.dumps(comparison,indent=2))
if __name__=='__main__':main()

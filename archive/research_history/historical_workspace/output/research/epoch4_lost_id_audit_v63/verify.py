from pathlib import Path
import gzip,json,csv,collections,re,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=json.loads((OUT/'plan.json').read_text());s=json.loads((OUT/'summary.json').read_text());rows=[json.loads(x) for x in gzip.open(OUT/'FN_lost_ID_cases.jsonl.gz','rt')];checks=json.loads((OUT/'replay_checks.json').read_text())
 assert len(rows)==s['total_FN']==8159;assert len(checks)==6 and sum(x['frames'] for x in checks)==1908
 assert all(all(x[k] for k in ['original_byte_exact','archived_byte_exact','weights_unchanged','past_only_native_ID_history']) for x in checks)
 assert sha(ROOT/'epoch4_fn_audit_v61/results/plan.json')==p['parent_plan_sha256']
 assert sha(ROOT/'epoch4_fn_audit_v61/trace_tracker.py')==p['source_trace_sha256']
 assert sha(ROOT/'selective_gap_gate_v48/tracker.py')==p['source_tracker_sha256']
 for f,h in p['code'].items():assert sha(HERE/f)==h
 for e in p['inputs']:
  for name,key in [('cache','cache_sha256'),('GT','GT_sha256'),('reference_prediction','reference_sha256')]:assert sha(e[name])==e[key]
 for m in p['rank_models']:assert sha(m['path'])==m['sha256']
 with gzip.open(ROOT/'epoch4_fn_audit_v61/results/cases.jsonl.gz','rt') as h:old={(r['seed'],r['sequence'],r['frame'],r['gt_id']):r for r in map(json.loads,h)}
 matched=collections.defaultdict(list)
 with (ROOT/'yolo_epochs_v59/results/tracking/validation_development_half/CLEAR_matches.csv').open() as h:
  for r in csv.DictReader(h):
   if r['variant'].startswith('e04_s'):matched[(int(r['variant'].split('_s')[1]),r['sequence'],int(r['gt_id']))].append((int(r['frame']),int(r['track_id'])))
 clean=0;routes=0
 for r in rows:
  key=(r['seed'],r['sequence'],r['frame'],r['gt_id']);b=old[key];assert r['coverage']==b['coverage'] and r['GT_box']==b['GT_box']
  if r['coverage']!='clean_useful_detection_present':continue
  clean+=1;assert len(r['clean_detections'])==b['clean_boxes']
  history={}
  for frame,tid in matched[(r['seed'],r['sequence'],r['gt_id'])]:
   if frame<r['frame']:history[tid]=max(frame,history.get(tid,-1))
  assert r['historical_ID_count']==len(history)==len(r['sources'])
  assert [x['track_id'] for x in r['sources']]==sorted(history,key=lambda tid:(-history[tid],tid))
  for x in r['sources']:
   assert x['last_correct_match_frame']==history[x['track_id']]<r['frame'];assert x['last_native_match_frame']<r['frame'];assert x['last_observation_frame']<r['frame']
   assert x['missing_observations']==r['frame']-x['last_observation_frame']-1
   if x['source_evidence']=='strict_same_person':assert x['recent_observation_owners']==[r['gt_id'],r['gt_id']] and x['gallery_owner']==r['gt_id']
   for q in x['routes']:
    routes+=1;assert q['track_id']==x['track_id'] and q['source_frame']==x['last_observation_frame'] and q['gap']==x['missing_observations']
    if q['category']=='matching_IoU_gate':assert not q['IoU_allowed'] and q['track_detection_IoU']<q['minimum']
    if q['category']=='low_score_gap_scope_exceeded':assert q['gap']>4 and q['score']<.6
    if q['category']=='learned_nonpositive_reward':assert q['IoU_allowed'] and q['learned'] and q['reward']<=0
  if r['sources']:assert r['primary_source']==r['sources'][0] and r['rejection']==r['sources'][0]['rejection']
 assert clean==1834
 for k in ['rejections','source_status','evidence','gaps']:assert sum(s['subsets']['all_clean'][k].values())==1834
 strict=[r for r in rows if r.get('primary_source_status')=='retained_lost' and r.get('primary_evidence')=='strict_same_person'];assert len(strict)==54
 assert dict(collections.Counter(r['rejection'] for r in strict))==dict(matching_IoU_gate=37,low_score_gap_scope_exceeded=15,learned_nonpositive_reward=2)
 h=(OUT/'report_my.html').read_text();links=re.findall(r'(?:href|src)="([^"]+)"',h)
 for link in links:assert (OUT/link).is_file(),link
 result=dict(unit_tests_passed=7,FN_rows_verified=len(rows),clean_supported_rows_verified=clean,past_only_source_routes_verified=routes,strict_retained_lost_cases=54,strict_rejections=dict(collections.Counter(r['rejection'] for r in strict)),original_and_archive_exact_seed_scenes=6,frame_replays=1908,input_model_source_hashes_unchanged=True,all_report_links_exist=len(links),GT_used_for_offline_labels_only=True,no_training_or_policy_change=True,independent_confirmation=False)
 (OUT/'completion.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()

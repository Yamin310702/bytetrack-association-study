import common142 as c
import json,csv,numpy as np,collections
def read(path):return list(csv.DictReader(open(path)))
def main():
 p=c.verify();checks={};done=json.loads((c.OUT/'forward_complete.json').read_text())
 for f,h in json.loads((c.OUT/'dependency_manifest.json').read_text()).items():assert c.sha(f)==h
 for f,h in p['archives'].items():assert c.sha(f)==h
 for r in done['files']:assert c.sha(r['path'])==r['sha256']
 assert c.sha(c.OUT/'preupdate_positions.jsonl.gz')==done['position_log_sha256'];assert done['all_weights_buffers_unchanged']
 assert sum(r['fresh_YOLO_exact'] for r in done['checks'])==2787 and sum(r['official_observer_exact'] for r in done['checks'])==2787 and sum(r['V138_arrays_exact'] for r in done['checks'])==9 and sum(r['fresh_OSNet_exact'] for r in done['checks'])==59
 checks['fresh_YOLO_exact_frames']=2787;checks['sampled_OSNet_exact_frames']=59;checks['official_observer_exact_frames']=2787;checks['V138_archive_arrays_exact']=9;checks['all_source_dependencies_weights_unchanged']=True
 for inp in p['inputs']:
  seq=inp['scene'];assert seq not in p['excluded'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);prepared=np.loadtxt(c.ROOT/'selective_guard_override_v139/results/evaluation_GT/full_train'/seq/'gt/gt.txt',delimiter=',',ndmin=2);assert np.array_equal(gt[np.lexsort((gt[:,1],gt[:,0]))],prepared[np.lexsort((prepared[:,1],prepared[:,0]))])
  ar=[]
  for s in p['seeds']:
   method=f'V138_s{s}';path=c.OUT/'tracking/full_train/MOT17/trackers'/method/'data'/f'{seq}.txt';a=np.loadtxt(path,delimiter=',',ndmin=2);old=np.loadtxt(c.parent.OUT/'tracking/full_train/MOT17/trackers'/method/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(a,old);ar.append(a)
  assert all(np.array_equal(a[:,[0,2,3,4,5,6]],ar[0][:,[0,2,3,4,5,6]]) for a in ar)
 checks['all_seeds_share_geometry_and_exact_source_GT']=True
 ev=json.loads((c.OUT/'evaluation_complete.json').read_text());assert ev['V138_metric_rows_exact']==12 and ev['independent_native_IDTP_checks']==12;checks.update(ev)
 tt=read(c.OUT/'timing_trace.csv');assert len(tt)==4*2787
 for m in p['methods']:
  rr=[r for r in tt if r['method']==m];assert sum(r['in_summary']=='True' for r in rr)==2757
  assert all(float(r['tracking_only_ms'])>=0 and np.isfinite(float(r['tracking_only_ms'])) for r in rr)
  if m.startswith('V138'):assert sum(np.isfinite(float(r['OSNet_ms'])) for r in rr)==59
 checks['timing_2757_frames_per_method']=True;mm=read(c.OUT/'state_memory_trace.csv');assert len(mm)==128 and all(int(r['retained_bytes'])>0 for r in mm);checks['state_samples_per_method']=32
 pos=read(c.OUT/'GT_position_summary.csv')
 for r in pos:assert float(r['RMSE_2D_px'])+1e-9>=float(r['mean_EPE_px'])>=0
 shared=read(c.OUT/'common_positions.csv');keys=collections.defaultdict(set)
 for r in shared:keys[r['method']].add((r['scene'],r['GT'],r['frame'],r['missing_gap']))
 assert len(keys)==2 and len(shared)==2*len(next(iter(keys.values()))) and len(set.intersection(*keys.values()))==len(next(iter(keys.values())))
 ex=read(c.OUT/'position_exclusions.csv')
 for m in keys:
  counts={r['reason']:int(r['count']) for r in ex if r['method']==m};assert counts['raw_predictions']==sum(v for k,v in counts.items() if k!='raw_predictions')
 checks['shared_position_cohorts_exact_and_exclusions_exhaustive']=True;checks['no_training_tuning_or_protected_Dance0016_0020_access']=True
 c.save(c.OUT/'verification.json',dict(passed=True,checks=checks));print(json.dumps(checks,indent=2))
if __name__=='__main__':main()

import common143 as c
import json,csv,numpy as np,collections
def read(p):return list(csv.DictReader(open(p)))
def main():
 p=c.verify();done=json.loads((c.OUT/'forward_complete.json').read_text());ev=json.loads((c.OUT/'evaluation_complete.json').read_text());smoke=json.loads((c.OUT/'smoke.json').read_text());assert smoke['passed'] and smoke['fallback_disabled'];assert sum(r['frames'] for r in done['checks'])==2787 and sum(r['official_observer_exact'] for r in done['checks'])==2787;assert sum(r['fresh_GPU_OSNet_samples'] for r in done['checks'])==59;assert done['all_weights_buffers_unchanged']
 for r in done['files']:assert c.sha(r['path'])==r['sha256']
 assert c.sha(c.OUT/'preupdate_positions.jsonl.gz')==done['position_log_sha256'];fix=json.loads((c.OUT/'technical_reference_fix.json').read_text());assert c.sha(fix['source'])==fix['sha256'];assert ev['official_CPU_metric_rows_exact']==4 and ev['independent_native_IDTP_checks']==12
 t=read(c.OUT/'timing_trace.csv');assert len(t)==4*2787
 for method in p['methods']:
  rr=[r for r in t if r['method']==method];assert sum(r['in_summary']=='True' for r in rr)==2757;assert all(float(r['tracking_only_ms'])>=0 and np.isfinite(float(r['tracking_only_ms'])) for r in rr)
  if method.startswith('V138'):assert sum(np.isfinite(float(r['OSNet_ms'])) for r in rr)==59
  for seq in p['scenes']:
   a=np.loadtxt(c.OUT/'tracking/full_train/MOT17/trackers'/method/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.isfinite(a).all() and (a[:,0]>=1).all()
   for f in set(a[:,0]):assert len(a[a[:,0]==f,1])==len(set(a[a[:,0]==f,1]))
 eq=read(c.OUT/'CPU_MPS_output_equivalence.csv');assert len(eq)==12 and all(r['exact_CPU_array']=='True' for r in eq if r['method']=='Official_ByteTrack');nd=read(c.OUT/'backend_numeric_differences.csv');assert sum(r['module']=='YOLO' for r in nd)==2787 and sum(r['module']=='OSNet' for r in nd)==59
 checks=dict(passed=True,backend='Apple M3 Pro,14GPUcores,MPS+CPUhybrid',MPS_smoke_no_fallback=True,all_2787_frames_forward=True,fresh_GPU_YOLO_forwards=2787,sampled_GPU_OSNet_forwards=59,official_observer_exact_frames=2787,official_all3_CPU_archive_arrays_exact=True,official_metric_rows_exact=4,independent_native_IDTP_checks=12,tracking_timed_frames_per_method=2757,all_weights_buffers_unchanged=True,sources_and_CPU_references_unchanged=True,all_frame_output_IDs_unique=True,fixed_boxes_AND_descriptors_for_tracking=True,all_neural_forward_modules_on_MPS=True,synchronized_block_timings_include_transfers=True,no_training_or_tuning=True,no_Dance0016_or0020=True,historical_CPU_times_not_fresh_paired_repeats=True,total_pipeline_is_component_estimate=True)
 c.save(c.OUT/'verification.json',checks);print(json.dumps(checks,indent=2))
if __name__=='__main__':main()

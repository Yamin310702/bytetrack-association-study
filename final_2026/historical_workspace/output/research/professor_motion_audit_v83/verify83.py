import bootstrap83 as c
import csv,json,numpy as np
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=c.verify()
 for r in p['inputs']:assert c.sha(r['path'])==r['sha256']
 aa=json.loads((c.OUT/'audit_checks.json').read_text());assert len(aa)==3 and all(r['V82_output_exact'] and r['all_frames_fresh_P3_detection_exact'] and r['OSNet_fresh_exact_frames']==10 for r in aa)
 q=read(c.OUT/'paired_centres.csv');assert len(q)>0;ex=json.loads((c.OUT/'query_exclusions.json').read_text());assert ex['all_motion_queries']==ex.get('uncertain_source',0)+ex.get('source_known_current_GT_missing',0)+len(q)
 maxblend=0.
 for r in q:
  assert r['scene'] in p['scenes'] and int(r['frame'])>p['boundaries'][r['scene']] and 1<=int(r['missing_gap'])<=4 and int(r['elapsed_frames'])==int(r['missing_gap'])+1
  source=np.array([float(r['source_w']),float(r['source_h'])]);gt=np.array([float(r['gt_x']),float(r['gt_y'])])
  for m in ['own_KF','official_KF_shadow','neural','blend']:
   value=np.array([float(r[m+'_x']),float(r[m+'_y'])]);assert np.isfinite(value).all();np.testing.assert_allclose(np.linalg.norm((value-gt)/source),float(r[m+'_EPE_WH']),rtol=1e-10,atol=1e-10)
  exact=.75*np.array([float(r['own_KF_x']),float(r['own_KF_y'])])+.25*np.array([float(r['neural_x']),float(r['neural_y'])]);actual=np.array([float(r['blend_x']),float(r['blend_y'])]);maxblend=max(maxblend,float(np.max(np.abs(exact-actual))))
 assert maxblend<1e-3
 traces=read(c.OUT/'timing_trace.csv');fresh=[r for r in traces if r['fresh_components_total_ms']!=''];assert len(traces)==1394 and len(fresh)==30
 for r in fresh:np.testing.assert_allclose(sum(float(r[k]) for k in ['prep_ms','YOLO_P3_decode_ms','motion_correction_ms','tracker_cached_appearance_ms','fresh_OSNet_ms']),float(r['fresh_components_total_ms']),rtol=1e-10)
 original=json.loads((c.OUT/'official_checks.json').read_text());assert len(original)==6 and all(r['scale']==1 and r['source_revision']=='d1bf0191adff59bc8fcfeaa0b33d3d1642552a99' for r in original)
 native=read(c.OUT/'tracking/validation/independent_identity.csv');assert len(native)==18 and all(r['independent_exact']=='True' for r in native)
 ours=read(c.OUT/'tracking/validation/combined_metrics.csv');old=read(c.b.OUT/'tracking/validation/combined_metrics.csv')
 for r in old:
  a=next(x for x in ours if x['variant']==r['variant'])
  for k in ['FN','FP','IDSW','Frag','IDF1','HOTA','IDTP','IDFP','IDFN']:np.testing.assert_allclose(float(a[k]),float(r[k]),rtol=1e-12)
 bench=read(c.OUT/'module_benchmark.csv');assert len(bench)==20 and all(int(r['repeats'])==25 and int(r['warmups'])==5 and float(r['median_ms'])>0 for r in bench)
 result=dict(passed=True,three_priorities_scoped=True,position_final_output_and_preassociation_predictions_separate=True,paired_queries=len(q),exclusion_denominator_reconciled=True,preassociation_same_V82_history=True,official_KF_shadow_not_full_official_association=True,blend_float32_reconstruction_max_px=maxblend,V82_output_exact_scenes=3,all_fresh_P3_detection_arrays_exact=True,fresh_OSNet_exact_frames=30,unchanged_V82_metrics=True,native_independent_IDTP_checks=18,official_same_detections_scale1=True,module_benchmark_fixed_counts_25repeats=True,no_cached_FPS_claimed_as_full_system=True,original_paper_YOLOX_full_pipeline_NOT_reproduced=True,no_training=True,no_09_13_or_V67=True,no_independent_dataset_claim=True)
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

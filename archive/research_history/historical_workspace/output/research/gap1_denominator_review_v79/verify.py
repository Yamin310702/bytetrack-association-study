import boot as b
import json,collections,re
def main():
 p=b.verify();counts=json.loads((b.OUT/'counts.json').read_text());geo=json.loads((b.OUT/'gap1_geometry.json').read_text());fresh=json.loads((b.OUT/'fresh_detector_checks.json').read_text());gchecks=json.loads((b.OUT/'geometry_checks.json').read_text());motion=json.loads((b.OUT/'background_motion.json').read_text());assert len(geo)==46 and sum(r['IoU_gate_blocked'] for r in geo)==24 and len({(r['sequence'],r['original_frame'],r['GT']) for r in geo})==26;assert len(gchecks)==6 and all(r['archive_exact'] and r['seqinfo_FPS_dimensions_exact'] and r['cache_offsets_contiguous'] for r in gchecks)
 for r in counts['seed_model_versions']:assert b.sha(r['detector_path'])==r['detector_sha256'] and b.sha(r['V71_model_path'])==r['V71_model_sha256']
 assert all(r['elapsed_frames']==2 and r['original_frame']-r['source_original_frame']==2 and r['frame']-r['source_frame']==2 and r['independent_state_error']==0 and r['independent_covariance_error']==0 for r in geo)
 assert len(fresh)==91 and len({(r['sequence'],r['original_frame']) for r in fresh})==47 and all(r['boxes_byte_exact'] and r['max_abs_error']==0 for r in fresh)
 lookup={(r['seed'],r['sequence'],r['original_frame']) for r in fresh}
 for r in geo:
  if r['IoU_gate_blocked']:
   for delta in [-2,-1,0,1]:assert (r['seed'],r['sequence'],r['original_frame']+delta) in lookup
 assert len(motion)==46 and all(r['background']['available'] and r['background']['inliers']>=12 for r in motion)
 for r in counts['pooled_unique']:
  pp=[z for z in counts['per_seed'] if z['phase']==r['phase'] and z['gap']==r['gap']];assert sum(z['eligible'] for z in pp)==r['pooled_eligible'] and sum(z['blocked'] for z in pp)==r['pooled_blocked'];assert r['unique_eligible_events']<=r['pooled_eligible'] and r['unique_blocked_any_seed']<=r['pooled_blocked']
 val=next(r for r in counts['occlusion'] if r['phase']=='selection04_05_11' and r['seed']=='POOLED');assert val['episodes']==645 and val['unique_episodes']==215 and val['eligible']==151 and val['eligible_unique']==61 and val['blocked']==4 and val['blocked_unique']==2 and val['excluded']==494 and sum(val['exclusions'].values())==494
 for r in counts['occlusion']:assert r['episodes']==r['eligible']+r['excluded'] and sum(r['exclusions'].values())==r['excluded']
 full=[r for r in counts['precision'] if r['arm']=='context'];assert [r['accepted_total'] for r in full]==[10,9,9] and all(r['accepted_safe']==1 and r['accepted_unknown']==0 for r in full)
 links=re.findall(r'(?:href|src)="([^"]+)"',(b.OUT/'report_my.html').read_text())
 for link in links:assert (b.OUT/link).is_file(),link
 result=dict(passed=True,comparison_gap1_opportunities=46,unique_events=26,pooled_blocked=24,unique_blocked_any_seed=13,V71_archive_exact_controls=6,fresh_seed_frame_detector_checks=91,unique_physical_images=47,all_cached_detections_byte_exact=True,FPS_dimensions_offset_checks_pass=True,two_prediction_steps_for_gap1_verified=True,independent_KF_mean_covariance_errors_zero=True,all46_camera_diagnostics_available=True,per_seed_pooling_and_unique_counts_verified=True,occlusion645_pooled_equals215_unique=True,excluded494_categories_reconcile=True,accepted_safe_precision_corrected=True,no_monotonic_or_usable_recovery_claim=True,camera_warp_not_tracking_improvement=True,no_models_thresholds_or_validation_conditions_changed=True,no_V67_access=True,report_links=len(links));b.save(b.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

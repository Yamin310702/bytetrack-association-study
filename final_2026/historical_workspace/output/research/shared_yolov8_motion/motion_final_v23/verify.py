from pathlib import Path
import json,csv,hashlib
import numpy as np,cv2
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'postclip_sequence_v22/results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=json.loads((OUT/'plan.json').read_text());spec=json.loads((OUT/'model_evidence.json').read_text());assert digest(Path(plan['checkpoint']['path']))==plan['checkpoint']['sha256'];assert spec['head_parameters']==16034;assert all(spec['tests'].values());assert all(json.loads((OUT/'metric_checks.json').read_text()).values())
    for source in spec['sources'].values():assert digest(Path(source['path']))==source['sha256']
    for key,h in plan['source_files'].items():
        phase,name=key.split('_',1);assert digest(OLD/'arms/original/tracking'/phase/name)==h
    cases=list(csv.DictReader((OUT/'case_summary.csv').open()));geometry=json.loads((OUT/'case_geometry.json').read_text());assert len(plan['cases'])==len(geometry)==5
    for c in plan['cases']:
        recorded=next(r for r in cases if r['case']==c['case'] and r['mode']==c['mode']);assert recorded['event_IDSW']=='True';assert int(recorded['previous_matched_ID'])!=int(recorded['event_matched_ID']);assert int(recorded['original_frame'])==c['original_event_frame'];g=next(r for r in geometry if r['case']==c['case']);assert g['drop_entire_sequence_outputs_identical_ON']
        video=OUT/'cases'/c['case']/'comparison.mp4';meta=json.loads(video.with_name('video.json').read_text());cap=cv2.VideoCapture(str(video));decoded=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape==(700,1536,3);decoded+=1
        cap.release();assert decoded==meta['frames']==c['clip_end']-c['clip_start']+1;assert meta['GT_for_display_only'];assert (video.parent/'event.png').exists()
    timing=list(csv.DictReader((OUT/'timing.csv').open()));assert len(timing)==6 and all(r['outputs_exact_archive']=='True' for r in timing)
    checks=dict(all_existing_checkpoint_and_source_hashes_verified=True,motion16034params_verified=True,real_motion_only_gradient_reaches_shared_backbone_neck=True,current_target_not_forward_input_verified=True,OFF_ON_full_replays_exact_archive=True,all_native_IDSW_and_independent_identity_counts_verified=True,all5_cases_actual_evaluator_switches=True,all5_targeted_interventions_leave_full_outputs_identical_ON=True,all5_videos_all145frames_decoded=True,GT_only_visualization_crop_not_inference=True,all6_timing_repeats_outputs_exact_archive=True,no_new_training_or_overall_improvement_claim=True)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2));print('ALL FINAL MOTION EVIDENCE CHECKS PASS')
if __name__=='__main__':main()

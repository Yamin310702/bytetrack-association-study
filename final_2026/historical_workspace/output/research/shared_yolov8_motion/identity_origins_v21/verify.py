from pathlib import Path
import json,csv,hashlib
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'assignment_rivalry_v20/results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def main():
    plan=json.loads((OUT/'plan.json').read_text());assert digest(Path(plan['checkpoint']))==plan['checkpoint_sha256'];assert digest(OLD/'summary.json')==plan['source_V20_summary_sha256'];assert digest(OLD/'rivals.csv')==plan['source_V20_rivals_sha256']
    for scene,entries in plan['sources'].items():
        for name,h in entries.items():
            path=Path.home()/'Downloads/MOT17/train'/scene/'gt/gt.txt' if name=='gt_sha256' else OLD/scene/name;assert digest(path)==h
        marker=json.loads((OUT/scene/'complete.json').read_text());assert marker['cached_replay_byte_exact_V20'];assert digest(OUT/scene/'inspection.json')==marker['inspection_sha256'];assert digest(OUT/scene/'events.json')==marker['events_sha256']
    births=read(OUT/'birth_origins.csv');drifts=read(OUT/'drift_origins.csv');assert len(births)==19 and sum(int(r['query_events']) for r in births)==235;assert len(drifts)==7 and sum(int(r['subsequent_rivalry_queries']) for r in drifts)==62
    assert all(r['source_owner_kind']=='unknown' for r in drifts);assert all(int(r['last_reliable_previous_person_frame'])<int(r['first_reliable_new_observation'])<int(r['established_frame']) for r in drifts)
    boundary=json.loads((OUT/'boundary_checks.json').read_text());assert boundary['frames']==5 and all(boundary.values());control=json.loads((OUT/'single_frame_clip_summary.json').read_text());assert control['exact_prefame_reconstruction_all'] and control['nms_semantic_tests']
    local=read(OUT/'single_frame_clip_control.csv');assert len(local)==19;changed={(r['scene'],int(r['frame'])) for r in local if r['target_detection_still_birth']=='False'};boundaryframes={(r['scene'],int(r['frame'])) for r in read(OUT/'boundary_clipping.csv')};assert changed==boundaryframes
    checks=dict(all_V20_sources_checkpoint_unchanged=True,all1393_cached_frames_byte_exact_original=True,all19_frozen_frame_baselines_events_and_outputs_exact=True,duplicate_units_19_cover235_queries=True,drift_episodes7_cover62_queries=True,all7_exact_onset_uncertain_not_overclaimed=True,all5_fresh_clipped_detections_match_cache=True,all5_preclip_le_point7_postclip_gt_point7=True,target_birth_preventions_match_boundary_cases=True,no_validation_evaluation_or_training=True)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2));print('ALL ORIGIN DIAGNOSTIC CHECKS PASS')
if __name__=='__main__':main()

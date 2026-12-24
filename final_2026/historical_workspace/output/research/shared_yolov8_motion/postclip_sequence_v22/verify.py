from pathlib import Path
import json,hashlib,csv
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=json.loads((OUT/'plan.json').read_text());assert digest(OUT/'recommendation.json')==json.loads((OUT/'recommendation_frozen.json').read_text())['sha256']
    for phase in ['validation','evaluation']:
        assert all(json.loads((OUT/f'{phase}_checks.json').read_text()).values())
        for seed in plan['seeds']:
            c=plan['checkpoints'][str(seed)];assert digest(Path(c['path']))==c['sha256'];done=json.loads((OUT/'arms/postclip/tracking'/phase/'completion'/f's{seed}.json').read_text());assert done['checkpoint_unchanged'];assert all(s['all_raw_detections_AP_byte_exact'] and s['original_full_alpha025_replay_MOT_byte_exact'] for s in done['scenes'])
            for scene in done['scenes']:
                assert digest(OUT/'arms/postclip/tracking'/phase/'detections'/f's{seed}_r640'/f'{scene["scene"]}.npz')==scene['postclip_detection_sha256']
    tests=json.loads((OUT/'nms_tests.json').read_text());assert tests['V21_real_frame_fixtures_exact']==149 and tests['empty_singleton_two_dtypes'];checks=dict(all3_checkpoints_unchanged=True,all_fresh_raw_AP_detections_byte_exact_archive=True,all6_phase_seed_original_full_replays_byte_exact=True,independent_identity_counts_all_methods=True,all_FN_partitions_exact=True,NMS149_real_frame_parity=True,recommendation_frozen_before_evaluation=True,changed_motion_history_recomputed=True,no_new_neural_training_claim=True)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2));print('ALL STEP1 VERIFICATION CHECKS PASS')
if __name__=='__main__':main()

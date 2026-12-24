from pathlib import Path
import json,csv,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'rollout_cases_v19/results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=json.loads((OUT/'plan.json').read_text());assert digest(Path(plan['source_checkpoint']))==plan['checkpoint_sha256'];assert digest(HERE.parent/'rollout_cases_v19/mine.py')==plan['source_miner_sha256']
    rivals=list(csv.DictReader((OUT/'rivals.csv').open()));assert len(rivals)==306;seen=0
    for scene in plan['scenes']:
        assert digest(OLD/scene/'cases.jsonl')==plan['source_case_hashes'][scene]
        root=OUT/scene;complete=json.loads((root/'complete.json').read_text());assert complete['original_replay_byte_exact'] and complete['V19_all_target_decisions_reproduced']
        outputs=np.loadtxt(root/'outputs.csv',delimiter=',',ndmin=2);bykey={(int(r[0]),int(r[1])):r[2:6] for r in outputs};snaps=json.loads((root/'stages.json').read_text());boxes={s['frame']:s['boxes'] for s in snaps}
        for r in [r for r in rivals if r['scene']==scene]:
            frame=int(r['frame']);winner=int(r['winner_track']);det=int(r['candidate_det']);assert (frame,winner) in bykey;assert np.array_equal(bykey[(frame,winner)],boxes[frame][det][:4]);assert float(r['winner_IoU'])>float(r['query_IoU']);seen+=1
    assert seen==306;v=json.loads((OUT/'verification.json').read_text());assert all(v.values());v.update(all306_positive_detections_have_winner_output_same_frame=True,all_source_V19_hashes_unchanged=True,all306_winner_IoU_strictly_larger=True);(OUT/'verification.json').write_text(json.dumps(v,indent=2));print('ALL RIVALRY VERIFICATION CHECKS PASS')
if __name__=='__main__':main()

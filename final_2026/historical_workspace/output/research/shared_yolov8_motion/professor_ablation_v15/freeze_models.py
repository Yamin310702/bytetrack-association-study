import protocol as q
import json
def main():
    plan=q.freeze();rows=[]
    for seed in q.SEEDS:
        matched=[]
        for arm in q.ARMS:
            summary=json.loads((q.path(arm,seed).parent/'summary.json').read_text());assert q.digest(q.path(arm,seed))==summary['checkpoint_sha256'];assert summary['updates']==720
            matched.append(summary);rows.append(dict(arm=arm,seed=seed,path=str(q.path(arm,seed)),sha256=summary['checkpoint_sha256'],detector_sha256=summary['detector_sha256']))
        assert len({(r['initial_detector_sha256'],r['initial_motion_sha256']) for r in matched})==1
        assert all(r['paired_order_hashes']==matched[0]['paired_order_hashes'] for r in matched)
    assert len({r['detector_sha256'] for r in rows if r['arm']=='frozen_motion'})==1
    path=q.OUT/'checkpoints_frozen.json'
    if path.exists():assert json.loads(path.read_text())==rows
    else:q.save(path,rows)
    q.save(q.OUT/'matched_training_checks.json',dict(same_initial_states_per_seed=True,same_data_order_updates_per_seed=True,frozen_detectors_same_all_seeds=True,all_9_checkpoints_hashed=True))
    print('ALL9 MATCHED CHECKPOINTS FROZEN')
if __name__=='__main__':main()

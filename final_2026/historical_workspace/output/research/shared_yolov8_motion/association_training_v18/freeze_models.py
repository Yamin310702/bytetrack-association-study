import assoc_config as q
import json
def main():
    q.freeze();tests=json.loads((q.OUT/'training_tests.json').read_text());assert tests['A_three_step_states_exact_V17_objective'] and tests['association_reaches_shared_backbone_neck_motion'];data=json.loads((q.OUT/'data_checks.json').read_text());assert data['groups_sha256']==q.digest(q.OUT/'association_groups.json');entries=[]
    for arm in q.ARMS:
        for seed in q.SEEDS:
            s=json.loads((q.path(arm,seed).parent/'summary.json').read_text());A=json.loads((q.path('A_effective',seed).parent/'summary.json').read_text());assert s['updates']==720 and s['paired_order_hashes']==A['paired_order_hashes'];assert s['initial_detector_sha256']==A['initial_detector_sha256'] and s['initial_motion_sha256']==A['initial_motion_sha256'];assert q.digest(q.path(arm,seed))==s['checkpoint_sha256']
            entries.append(dict(arm=arm,seed=seed,path=str(q.path(arm,seed)),sha256=s['checkpoint_sha256'],detector_sha256=s['detector_sha256'],reused_A=arm=='A_effective'))
    path=q.OUT/'training_frozen.json'
    if path.exists():assert json.loads(path.read_text())==entries
    else:q.save(path,entries)
    q.save(q.OUT/'matched_training_checks.json',dict(all9_same_initialization_perseed=True,all9_same_orders_720updates=True,all9_checkpoints_frozen=True,A_reference_reuse_parity_verified=True,groups_sha256=data['groups_sha256']));print('ALL9 A/B/C MODELS FROZEN')
if __name__=='__main__':main()

import alpha_config as q
import json
def main():
    q.freeze();assert all(json.loads((q.OUT/'training_tests.json').read_text()).values());entries=[]
    for alpha in q.ALPHAS:
        for seed in q.SEEDS:
            if alpha==1:
                old=json.loads((q.path(alpha,seed).parent/'summary.json').read_text());entry=dict(alpha=alpha,seed=seed,path=str(q.path(alpha,seed)),sha256=old['checkpoint_sha256'],detector_sha256=old['detector_sha256'],reused_V15_alpha1=True)
            else:
                s=json.loads((q.path(alpha,seed).parent/'summary.json').read_text());old=json.loads((q.path(1.,seed).parent/'summary.json').read_text());assert s['updates']==720 and s['alpha_in_loss'] and s['paired_order_hashes']==old['paired_order_hashes'];assert s['initial_detector_sha256']==old['initial_detector_sha256'] and s['initial_motion_sha256']==old['initial_motion_sha256']
                entry=dict(alpha=alpha,seed=seed,path=str(q.path(alpha,seed)),sha256=s['checkpoint_sha256'],detector_sha256=s['detector_sha256'],reused_V15_alpha1=False)
            assert q.digest(q.path(alpha,seed))==entry['sha256'];entries.append(entry)
    path=q.OUT/'training_frozen.json'
    if path.exists():assert json.loads(path.read_text())==entries
    else:q.save(path,entries)
    q.save(q.OUT/'matched_training_checks.json',dict(all9_initializations_and_orders_matched=True,all9_720updates=True,all_checkpoints_frozen_before_tracking=True,alpha1_reference_reuse_verified=True))
    print('ALL9 ALPHA TRAINING CHECKPOINTS FROZEN')
if __name__=='__main__':main()

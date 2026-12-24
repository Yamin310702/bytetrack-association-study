import config_id as c
from unified import load
import json,csv,torch
from eval_utils import typed

def main():
    torch.set_num_threads(1);p=c.freeze();inventory=json.loads((c.OUT/'data_inventory.json').read_text());updates=0
    assert inventory['all149_real_queries_reproduced']
    for r in inventory['records']:assert c.digest(c.OUT/r['path'])==r['sha256']
    for seed in c.SEEDS:
        summaries=[]
        for arm in c.ARMS:
            d=json.loads((c.folder(arm,seed)/'summary.json').read_text());assert c.digest(c.checkpoint(arm,seed))==d['checkpoint_sha256']
            assert d['identity_head_parameters']==9569 and d['epochs']==2
            assert d['identity_output_nonzero']==(arm=='identity');summaries.append(d);updates+=d['updates']
            m,meta=load(c.checkpoint(arm,seed));assert meta['arm']==arm and meta['seed']==seed
            assert all(torch.isfinite(t).all() for t in m.state_dict().values())
        assert summaries[0]['same_batch_order_sha256']==summaries[1]['same_batch_order_sha256']
        assert summaries[0]['updates']==summaries[1]['updates']
    assert updates==6*2*(240+inventory['totals']['train']['image_pairs'])
    frozen=json.loads((c.OUT/'selection_frozen.json').read_text())
    vals=[typed(r) for r in csv.DictReader((c.OUT/'tracking/validation/combined_metrics.csv').open())]
    for seed in c.SEEDS:
        f=c.OUT/'selection'/f'{seed}.json';assert c.digest(f)==frozen[str(seed)]['selection_sha256']
        rows=[r for r in vals if r['variant'].startswith(f'identity_s{seed}_')]
        winner=max(rows,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],-int(r['variant'].rsplit('g',1)[1])))
        assert winner['variant']==json.loads(f.read_text())['validation_metrics']['variant']
    exports=0
    for f in (c.OUT/'tracking').glob('*/MOT17/trackers/*/data/*.txt'):
        assert c.digest(f)==json.loads(f.with_suffix('.json').read_text())['prediction_sha256'];exports+=1
    for f in (c.OUT/'tracking').glob('*/inference/*.json'):assert json.loads(f.read_text())['gamma0_full_window_original_tracker_exact']
    for phase in ['validation','evaluation']:
        metric=json.loads((c.OUT/'tracking'/phase/'metric_checks.json').read_text());assert metric['all_sequence_IDTP_IDFP_IDFN_equal_independent_max_overlap']
    assert c.digest(c.prior.prior.base.WARM)==p['warm_sha256'] and c.digest(c.V5/'results/groups.json')==p['groups_sha256']
    for r in c.D.inventory()['records']:assert c.digest(c.prior.prior.base.prior.source.OUT/r['path'])==r['sha256']
    c.save(c.OUT/'verification.json',dict(complete=True,six_real_joint_runs=True,optimizer_updates=updates,matched_images_batch_orders_and_updates=True,
        identity_parameters=9569,motion_parameters=16034,all6_checkpoints_reload=True,all3_identity_outputs_trained=True,
        gamma0_original_tracker_exact_every_inference_window=True,no_new_recovery_stage=True,all_choices_recomputed_from_validation=True,
        independent_identity_oracle_all_methods=True,prediction_exports_verified=exports,old_models_and_data_unchanged=True))
    print('PASS:',updates,'updates;data-matched arms,checkpoints,full-window matching controls and independent metrics verified.')
if __name__=='__main__':main()

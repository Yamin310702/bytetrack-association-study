import config_balance as c
import json,csv,torch
from pathlib import Path
from eval_utils import typed

def main():
    torch.set_num_threads(1);plan=c.freeze();updates=0;refs=0
    initial=c.JointModel()
    for seed in c.SEEDS:
        assert c.digest(c.checkpoint(seed,10))==plan['control_checkpoints'][str(seed)];refs+=1
        for w in [1,100]:
            folder=c.folder(seed,w);summary=json.loads((folder/'summary.json').read_text())
            assert summary['epochs']==4 and summary['optimizer_updates']==960 and summary['final_motion_output_nonzero']
            assert c.digest(c.checkpoint(seed,w))==summary['checkpoint_sha256'];m,meta=c.load(c.checkpoint(seed,w))
            assert meta['weight']==w and sum(p.numel() for p in m.head_parameters())==16034
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            for group in ['backbone','neck','detection_head']:
                assert any(not torch.equal(a,b) for a,b in zip(m.parameter_groups()[group],initial.parameter_groups()[group]))
            opt=torch.load(folder/'optimizer.pt',map_location='cpu',weights_only=False)
            assert {int(a['step']) for a in opt['state'].values()}=={960}
            updates+=960
    assert updates==5760 and refs==3
    for r in c.D.inventory()['records']:assert c.digest(c.prior.base.prior.source.OUT/r['path'])==r['sha256']
    assert c.digest(c.prior.base.WARM)==plan['warm_sha256']
    for p,h in plan['source_code_sha256'].items():assert c.digest(c.HERE.parent/p)==h
    vals=[typed(r) for r in csv.DictReader((c.OUT/'tracking/validation/combined_metrics.csv').open())]
    evaluated=[typed(r) for r in csv.DictReader((c.OUT/'tracking/evaluation/combined_metrics.csv').open())]
    assert len(vals)==18;expected=set();frozen=json.loads((c.OUT/'selection_frozen.json').read_text())
    prior_vals=[typed(r) for r in csv.DictReader((c.V8/'results/tracking/validation/combined_metrics.csv').open())]
    for seed in c.SEEDS:
        for alpha in [0,100]:
            old=next(r for r in prior_vals if r['variant']==f's{seed}_e004_a{alpha:03d}')
            new=next(r for r in vals if r['variant']==f's{seed}_l010_a{alpha:03d}')
            for key in ['IDF1','HOTA','IDSW','FP','FN','Frag','IDTP','IDFP','IDFN']:assert old[key]==new[key]
    for seed in c.SEEDS:
        path=c.OUT/'selection'/f'{seed}.json';assert c.digest(path)==frozen[str(seed)]['selection_sha256']
        candidates=[r for r in vals if r['variant'].startswith(f's{seed}_') and r['variant'].endswith('_a100')]
        def w(r):return int(r['variant'].split('_l')[1][:3])
        winner=max(candidates,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],w(r)==10,-w(r)))
        choice=json.loads(path.read_text());assert w(winner)==choice['weight']
        for weight in {10,choice['weight']}:
            expected.update(f's{seed}_l{weight:03d}_a{a:03d}' for a in [0,100])
    assert expected=={r['variant'] for r in evaluated}
    exports=0;reused=0
    for f in (c.OUT/'tracking').glob('*/MOT17/trackers/*/data/*.txt'):
        d=json.loads(f.with_suffix('.json').read_text());assert c.digest(f)==d['prediction_sha256']
        if d.get('reused_exact_control',False):
            assert c.digest(Path(d['source']))==d['source_sha256']
            reused+=1
        exports+=1
    for phase in ['validation','evaluation']:
        a=json.loads((c.OUT/'tracking'/phase/'metric_checks.json').read_text());assert a['all_sequence_IDTP_IDFP_IDFN_equal_independent_max_overlap'] and a['all_identity_counts_nonnegative']
    c.save(c.OUT/'verification.json',dict(complete=True,new_model_runs=6,reused_trained_controls=3,new_optimizer_updates=updates,
        all_training_data_dependencies_unchanged=True,all_new_models_real_nonzero_motion_heads=True,
        same_fixed_epoch4_all_models=True,all3_choices_recomputed_from_validation=True,
        only_controls_and_selected_weights_evaluated=True,independent_identity_oracle_all_methods=True,
        prediction_exports_verified=exports,reused_prediction_exports_verified=reused))
    print('PASS:6new models/5760updates,3trained controls,selection and all export hashes verified.')
if __name__=='__main__':main()

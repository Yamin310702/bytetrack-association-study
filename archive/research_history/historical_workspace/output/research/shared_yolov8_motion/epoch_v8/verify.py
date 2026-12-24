"""Checkpoint/data integrity, optimizer steps, exact replay and selection rules."""
import study as s
import json,csv
import torch
from eval_utils import typed

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);plan=s.freeze();total_updates=0;checkpoint_count=0
    for seed in s.SEEDS:
        folder=s.folder(seed);summary=json.loads((folder/'summary.json').read_text())
        assert summary['epochs']==12 and summary['optimizer_updates']==2880 and not summary['early_stopping']
        total_updates+=summary['optimizer_updates']
        for epoch in [0]+s.EPOCHS:
            path=s.checkpoint(seed,epoch);assert s.digest(path)==summary['checkpoints'][str(epoch)]
            model,meta=s.load(path);assert meta['epoch']==epoch and meta['seed']==seed
            assert sum(p.numel() for p in model.head_parameters())==16034
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            if epoch>0:assert torch.count_nonzero(model.residual_head[-1].weight)>0
            checkpoint_count+=1
        last=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        assert last['epoch']==12
        steps={int(v['step']) for v in last['optimizer']['state'].values()}
        assert steps=={2880},steps
        if seed==s.SEEDS[0]:assert any(r.get('fresh_process_bitwise_replay',False) for r in summary['prefix_exactness'])
    assert total_updates==8640
    for r in s.D.inventory()['records']:assert s.digest(s.base.prior.source.OUT/r['path'])==r['sha256']
    assert s.digest(s.base.WARM)==plan['warm_sha256']
    assert s.digest(s.base.prior.source.OUT/'data_inventory.json')==plan['inventory_sha256']
    assert s.digest(s.base.prior.source.OUT/'scaler.json')==plan['scaler_sha256']
    for name,wanted in plan['dependency_sha256'].items():assert s.digest(s.HERE.parent/name)==wanted
    frozen=json.loads((s.OUT/'selection_frozen.json').read_text())
    validation=[typed(r) for r in csv.DictReader((s.OUT/'tracking/validation/combined_metrics.csv').open())]
    evaluated=[typed(r) for r in csv.DictReader((s.OUT/'tracking/evaluation/combined_metrics.csv').open())]
    expected={'epoch0_reference'}
    for seed in s.SEEDS:
        path=s.OUT/'selection'/f'{seed}.json';assert s.digest(path)==frozen[str(seed)]['selection_sha256']
        choice=json.loads(path.read_text());assert choice['epoch'] in s.EPOCHS and choice['alpha']==1.
        candidates=[r for r in validation if r['variant'].startswith(f's{seed}_') and r['variant'].endswith('_a100')]
        winner=max(candidates,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],-int(r['variant'].split('_e')[1][:3])))
        assert winner['variant']==choice['variant']
        expected.update(f"s{seed}_e{choice['epoch']:03d}_a{a:03d}" for a in [0,100])
    assert {r['variant'] for r in evaluated}==expected
    assert len(validation)==31 and len(evaluated)==7
    changed_identity_rows=0
    for phase in ['validation','evaluation']:
        root=s.OUT/'tracking'/phase
        checks=json.loads((root/'metric_checks.json').read_text())
        assert checks['all_sequence_IDTP_IDFP_IDFN_equal_independent_max_overlap']
        before=list(csv.DictReader((s.HERE/'metric_audit_before_fix'/phase/'metrics.csv').open()))
        after=list(csv.DictReader((root/'metrics.csv').open()))
        for row in after:
            old=next(a for a in before if a['sequence']==row['sequence'] and a['variant']==row['variant'])
            for key in ['FP','FN','IDSW','Frag','HOTA']:assert float(row[key])==float(old[key])
            changed_identity_rows+=int(float(row['IDF1'])!=float(old['IDF1']))
            assert all(int(row[k])>=0 for k in ['IDTP','IDFP','IDFN'])
    assert changed_identity_rows>0
    allocation=json.loads((s.OUT/'metric_allocation_checks.json').read_text())
    assert allocation['explicit_out_preserves_both_inputs'] and allocation['all3_selected_epochs_unchanged']
    exports=0
    for path in (s.OUT/'tracking').glob('*/MOT17/trackers/*/data/*.txt'):
        meta=json.loads(path.with_suffix('.json').read_text());assert s.digest(path)==meta['prediction_sha256'];exports+=1
    s.save(s.OUT/'verification.json',dict(complete=True,trained_epochs_12_all3=True,early_stopping=False,
        checkpoint_count=checkpoint_count,optimizer_updates=total_updates,all_optimizer_step_counters_2880=True,
        all15_trained_heads_nonzero=True,fresh_process_3step_replay_exact=True,source_data_dependencies_warm_weights_unchanged=True,
        all3_choices_recomputed_from_validation_only=True,only_selected_epochs_in_evaluation=True,
        validation_methods=31,evaluation_methods=7,exports_hashed=exports,
        identity_rows_corrected=changed_identity_rows,all_identity_counts_independently_verified=True,
        metric_fix_no_retraining=True,all_CLEAR_HOTA_fields_unchanged_by_identity_fix=True,
        old_V7_training_bitwise_reproduction_claim=False,single_thread_controlled_sweep=True))
    print('PASS:',checkpoint_count,'checkpoints,',total_updates,'updates,',exports,'export hashes; validation-only choices verified.')
if __name__=='__main__':main()

import config_early as c
from pathlib import Path
import json,csv,torch,inspect,hashlib
import track_unified as old

def main():
    torch.set_num_threads(1);plan=c.freeze();d=json.loads((c.OUT/'data_inventory.json').read_text());records=d['records'];total=0
    assert d['all_originals_retained'] and d['validation_exactly_unchanged']
    assert d['totals']['small']['pairs']==325 and d['totals']['expanded']['pairs']==888 and d['totals']['expanded']['source_identities']==141
    for r in records:
        assert c.digest(Path(r['path']))==r['sha256']
        if r['origin']!='original':assert r['partition']=='train' and r['scene'] in c.previous.prior.prior.base.TRAIN
    prior=json.loads((c.V10/'results/data_inventory.json').read_text())
    oldval={str((c.V10/'results'/r['path']).resolve()):r['sha256'] for r in prior['records'] if r['partition']=='validation'}
    newval={r['path']:r['sha256'] for r in records if r['partition']=='validation'}
    assert newval==oldval
    frozen=json.loads((c.OUT/'checkpoints_frozen.json').read_text())
    for seed in c.SEEDS:
        arms=[]
        for arm in c.ARMS:
            folder=c.folder(arm,seed);s=json.loads((folder/'summary.json').read_text());hist=list(csv.DictReader((folder/'epochs.csv').open()))
            best=float('inf');best_round=0;wait=0;stop=0
            for r in hist[1:]:
                value=float(r['identity_BCE']);number=int(r['round'])
                if value<best-c.MIN_DELTA:best=value;best_round=number;wait=0
                else:wait+=1
                stop=number
                if wait>=c.PATIENCE:break
            assert best_round==s['best_round'] and stop==s['rounds_run'] and s['best_BCE']==best
            assert s['updates']==stop*339 and s['best_updates']==best_round*339
            assert c.digest(folder/'best.pt')==s['best_sha256']==c.digest(folder/f'round{best_round:03d}.pt')
            m,meta=c.load(folder/'best.pt');assert meta['round']==best_round and meta['seed']==seed
            assert all(torch.isfinite(v).all() for v in m.state_dict().values());total+=s['updates'];arms.append(s)
            key=f'{arm}_{seed}';assert c.digest(folder/'summary.json')==frozen[key]['summary_sha256'] and s['best_sha256']==frozen[key]['checkpoint_sha256']
            if arm=='small_ES':
                assert s['small_round2_exact_V10']
                a=torch.load(folder/'round002.pt',weights_only=False,map_location='cpu')['state_dict'];b=torch.load(c.previous.checkpoint('identity',seed),weights_only=False,map_location='cpu')['state_dict']
                assert all(torch.equal(v,b[k]) for k,v in a.items())
        n=min(len(a['task_order_hashes']) for a in arms);assert arms[0]['task_order_hashes'][:n]==arms[1]['task_order_hashes'][:n]
        assert c.digest(c.previous.checkpoint('identity',seed))==plan['old_fixed2_sha256'][str(seed)]
    count=0;reused=0
    for f in (c.OUT/'tracking').glob('*/MOT17/trackers/*/data/*.txt'):
        meta=json.loads(f.with_suffix('.json').read_text());assert c.digest(f)==meta['prediction_sha256'];count+=1
        if meta.get('reused_fixed2'):assert c.digest(Path(meta['source']))==meta['source_sha256'];reused+=1
    for phase in ['validation','evaluation']:
        checks=json.loads((c.OUT/'tracking'/phase/'metric_checks.json').read_text());assert checks['all_sequence_IDTP_IDFP_IDFN_equal_independent_max_overlap']
        assert len(checks['methods'])==18
    code=json.loads((c.OUT/'inference_code.json').read_text());assert hashlib.sha256(inspect.getsource(old.infer).encode()).hexdigest()==code['source_function_sha256']
    for name,h in plan['source_code_sha256'].items():assert c.digest(c.V10/name)==h
    c.save(c.OUT/'verification.json',dict(complete=True,six_early_stopping_runs=True,optimizer_updates=total,
        validation_identity_data_byte_exact=True,new_data_training_scenes_only=True,all_original_training_pairs_retained=True,
        same339_updates_per_round=True,same_task_order_common_rounds=True,all3_small_first2rounds_exact_V10=True,
        all_best_epochs_recomputed_from_identity_validation_BCE=True,all_best_checkpoints_reload=True,
        no_tracking_epoch_or_gamma_reselection=True,fixed_gamma=c.GAMMAS,original_inference_function_code_reused=True,
        independent_identity_oracle_all_methods=True,prediction_exports_verified=count,reused_fixed2_exports=reused))
    print('PASS:',total,'training updates;ESchoices/data budgets/prefixes/unchanged policy/checkpoints/exports verified.')
if __name__=='__main__':main()

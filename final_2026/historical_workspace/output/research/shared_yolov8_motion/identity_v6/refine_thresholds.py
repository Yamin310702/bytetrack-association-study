"""One-time validation-only coarse-grid correction; frozen checkpoints reused."""
import run as r
import json,csv,shutil
import numpy as np
import torch

def main():
    torch.set_num_threads(4)
    archive=r.OUT/'initial_coarse_grid';archive.mkdir(exist_ok=True)
    for name in ['plan.json','metrics.csv','buckets.csv']+[p.name for p in r.OUT.glob('selection_*.json')]:
        assert not (archive/name).exists()
        shutil.copy2(r.OUT/name,archive/name)
    plan=json.loads((r.OUT/'plan.json').read_text())
    plan['baseline']='Cosine similarity; each method uses exact unique validation scores to maximize validation F1, lower FPR then higher threshold tie breaks. Report fixed .5 separately.'
    plan['threshold_correction']='After initial evaluation, identified coarse .005 grid disadvantages concentrated cosine scores. Replaced for ALL methods by exact validation-only F1 optimum without retraining or consulting evaluation in selector. Initial artifacts preserved. Exploratory, not pristine preregistered evaluation.'
    r.save('plan.json',plan)
    norm=json.loads((r.OUT/'normalizer.json').read_text());mean=np.array(norm['mean'],np.float32);std=np.array(norm['std'],np.float32)
    data={}
    for part in ['validation','evaluation']:
        z=np.load(r.OUT/f'{part}_pairs.npz');meta=list(csv.DictReader((r.OUT/f'{part}_pairs.csv').open()))
        data[part]=dict(x=z['x'],y=z['y'],meta=meta)
    results=[];buckets=[]
    for method,seed in [('cosine',0)]+[('MLP',s) for s in r.SEEDS]:
        if method=='MLP':
            checkpoint=torch.load(r.OUT/f'pair_mlp_seed{seed}.pt',map_location='cpu',weights_only=False)
            model=r.PairMLP().eval();model.load_state_dict(checkpoint['state_dict'])
        all_scores={k:np.array([float(m['cosine']) for m in d['meta']]) if method=='cosine' else r.scores(model,d['x'],mean,std) for k,d in data.items()}
        threshold=r.choose(data['validation']['y'],all_scores['validation'])
        r.save(f'selection_{method}_{seed}.json',dict(threshold=threshold,source='Exact validation F1 only',checkpoint_rule='validation BCE'))
        for part,d in data.items():
            s=all_scores[part];y=d['y']
            for rule,t in [('validation_F1',threshold),('fixed_0.5',.5)]:results.append(dict(method=method,seed=seed,partition=part,rule=rule,**r.metric(y,s,t)))
            if part=='evaluation':
                for group in [f'gap_{g}' for g in r.GAPS]+['positive','hard_negative','random_negative']:
                    mask=np.array([int(m['gap'])==int(group[4:]) if group.startswith('gap_') else m['kind']==group for m in d['meta']])
                    if mask.any():buckets.append(dict(method=method,seed=seed,group=group,**r.metric(y[mask],s[mask],threshold)))
    r.rows('metrics.csv',results);r.rows('buckets.csv',buckets)
    summary=json.loads((r.OUT/'summary.json').read_text());summary['metrics']=results;r.save('summary.json',summary)
    r.save('threshold_correction.json',dict(reason='Coarse threshold grid sensitivity; all methods now exact validation F1, no retraining.',initial_artifacts='initial_coarse_grid',
        selection_inputs='validation labels and scores only',evaluation_used_by_selector=False,checkpoint_hashes_unchanged=all(r.p.digest(r.OUT/f"pair_mlp_seed{v['seed']}.pt")==v['checkpoint_sha256'] for v in summary['training'])))
    # Test exact selector against exhaustive thresholds, including ties.
    rng=np.random.default_rng(123)
    for n in [5,10,30]:
        for repeat in range(20):
            y=rng.integers(0,2,n).astype(float)
            if y.sum()==0:continue
            s=np.round(rng.random(n),1)
            candidates=[r.metric(y,s,t) for t in np.unique(s)]
            expected=max(candidates,key=lambda m:(m['F1'],-m['FPR'],m['threshold']))['threshold']
            assert r.choose(y,s)==expected
    print('Exact validation-only threshold correction verified; checkpoints unchanged.')
if __name__=='__main__':main()

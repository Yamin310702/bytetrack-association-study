"""Diagnostic tiny-batch fitting on inner-training scenes only; no model tuning/deployment."""
import csv,hashlib,importlib.util,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'neural_recovery_study'));import runtime as n
BASE=ROOT/'neural_recovery_study/results'
def write(name,rows):n.c.c.write(OUT/name,rows)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    plan=json.loads((BASE/'plan.json').read_text());fold=plan['outer_folds'][0]
    with np.load(BASE/'training_pairs.npz') as f:b,h,lengths,y,scenes=f['base'],f['history'],f['lengths'],f['labels'],f['scenes']
    audit=list(csv.DictReader((BASE/'pair_label_audit.csv').open()));usable=[q for q in audit if int(q['label'])>=0];assert len(usable)==len(y)==517
    for i,q in enumerate(usable):
        assert scenes[i]==q['sequence'] and y[i]==int(q['label'])
        assert int(q['label'])==int(bool(q['target_GT']) and q['target_GT']==q['source_GT'])
    groups=defaultdict(list)
    for i in range(len(y)):
        key=hashlib.sha256(b[i].tobytes()+h[i].tobytes()+lengths[i].tobytes()).hexdigest();groups[key].append(i)
    conflicts=[ids for ids in groups.values() if len({int(y[i]) for i in ids})>1]
    duplicate_groups=sum(len(v)>1 for v in groups.values())
    train=np.flatnonzero(np.isin(scenes,fold['training']));assert not np.isin(scenes[train],[fold['test']]+fold['validation']).any()
    rng=np.random.default_rng(20261124);sample=np.r_[rng.choice(train[y[train]==1],16,replace=False),rng.choice(train[y[train]==0],16,replace=False)];rng.shuffle(sample)
    scaler=n.fit_scaler(b[sample],h[sample],lengths[sample]);inputs=n.transform(b[sample],h[sample],lengths[sample],scaler);target=torch.from_numpy(y[sample].astype(np.float32))
    rows=[];curves=[]
    for kind in ['mlp','gru']:
        for seed in [20261124,20261125]:
            torch.manual_seed(seed);model=n.MLP() if kind=='mlp' else n.GRU();lossfn=nn.BCEWithLogitsLoss();opt=torch.optim.Adam(model.parameters(),lr=.01)
            with torch.inference_mode():initial=float(lossfn(model(*inputs),target))
            stop=1200
            for step in range(1,1201):
                model.train();opt.zero_grad();loss=lossfn(model(*inputs),target);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                model.eval()
                with torch.inference_mode():logits=model(*inputs);current=float(lossfn(logits,target));acc=float(((logits>=0)==(target==1)).float().mean())
                if step==1 or step%10==0:curves.append(dict(model=kind,seed=seed,step=step,train_BCE=current,train_accuracy=acc))
                if current<.02 and acc==1.:stop=step;break
            score=torch.sigmoid(logits).detach().numpy();rows.append(dict(model=kind,seed=seed,N=32,positive=16,negative=16,initial_BCE=initial,final_BCE=current,accuracy=acc,steps=stop,passed=current<.02 and acc==1.,minimum_positive_score=float(score[y[sample]==1].min()),maximum_negative_score=float(score[y[sample]==0].max())))
            (OUT/'tiny_models').mkdir(exist_ok=True);torch.save(dict(state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scaler.items()},sample_indices=sample.tolist(),note='Diagnostic tiny training batch only, not a production tracker'),OUT/'tiny_models'/(kind+'_'+str(seed)+'.pt'))
            print(rows[-1],flush=True)
    write('tiny_batch_results.csv',rows);write('tiny_batch_curves.csv',curves);write('tiny_batch_samples.csv',[dict(index=int(i),sequence=str(scenes[i]),label=int(y[i])) for i in sample])
    n.c.m.study.save_json(OUT/'learnability_checks.json',dict(labels_recomputed_consistent=True,usable_labels=len(y),exact_duplicate_feature_groups=duplicate_groups,conflicting_exact_feature_groups=len(conflicts),tiny_batch_only_inner_training_scenes=fold['training'],excluded_test_scene=fold['test'],excluded_validation_scenes=fold['validation'],all_four_tiny_runs_pass=all(q['passed'] for q in rows),warning='Fitting 32 examples shows optimization/capacity works on this subset; does not prove label correctness, generalization or tracking improvement. No original checkpoint or threshold modified.'))
if __name__=='__main__':main()

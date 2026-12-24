"""Train and evaluate MLP/GRU/LSTM/causal-TCN under the identical protocol."""
import importlib.util,json,sys
import numpy as np
import torch
from torch import nn
import common as a
from networks import KINDS,create_model,fit_scaler,transform,make_scorer


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m


previous=load_module('architecture_expanded_sampling',a.EXPANDED/'train.py')
reference=load_module('architecture_reference_evaluation',a.ORIGINAL/'train.py');reference.a=a


def fit(kind,train,val,arrays,seed):
    b,h,ll,y=arrays;assert set(y[train])=={0,1}
    scaler=fit_scaler(b[train],h[train],ll[train]);tb,th,tl=transform(b[train],h[train],ll[train],scaler)
    vb,vh,vl=transform(b[val],h[val],ll[val],scaler)
    train_y=torch.tensor(y[train],dtype=torch.float32);val_y=torch.tensor(y[val],dtype=torch.float32)
    torch.manual_seed(seed);model=create_model(kind);initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    pos=int(y[train].sum());neg=len(train)-pos;weight=float(np.clip(neg/pos,.2,20))
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight));val_criterion=nn.BCEWithLogitsLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    rng=np.random.default_rng(seed);best=float('inf');state=None;stale=0;history=[];best_epoch=0
    for epoch in range(1,151):
        model.train();order=rng.permutation(len(train));total=0.
        for start in range(0,len(order),64):
            ids=torch.tensor(order[start:start+64]);optimizer.zero_grad()
            loss=criterion(model(tb[ids],th[ids],tl[ids]),train_y[ids]);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval()
        with torch.inference_mode():v=float(val_criterion(model(vb,vh,vl),val_y))
        history.append(dict(epoch=epoch,train_weighted_BCE=total/len(train),validation_BCE=v))
        if v<best-1e-6:
            best=v;state={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=20:break
    model.load_state_dict(state);model.eval()
    with torch.inference_mode():scores=torch.sigmoid(model(vb,vh,vl)).numpy()
    cutoff,sweep=reference.choose_threshold(scores,y[val])
    assert any(not torch.equal(v,model.state_dict()[k]) for k,v in initial.items())
    return model,scaler,dict(best_epoch=best_epoch,epochs_run=len(history),validation_BCE=best,
        cutoff=cutoff,pos_weight=weight,parameters=sum(p.numel() for p in model.parameters()),weights_changed=True),history,sweep


def main():
    tests=json.loads((a.HERE/'test_checks.json').read_text());assert tests['all4_real_gradient_updates']
    plan=a.freeze();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    a.MODELS.mkdir(exist_ok=True)
    with np.load(a.ORIGINAL/'results/training_pairs.npz') as f:ob,oh,ol,oy,os=[f[k] for k in ['base','history','lengths','labels','scenes']]
    with np.load(a.EXPANDED/'results/training_pairs.npz') as f:eb,eh,el,ey,es,states,tids=[f[k] for k in ['base','history','lengths','labels','scenes','source_states','track_ids']]
    b=np.concatenate([ob,eb]);h=np.concatenate([oh,eh]);ll=np.r_[ol,el];y=np.r_[oy,ey]
    n_original=len(oy);split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
    methods=['F1_reference','IoU_validation_gate']+[f'{kind.upper()}_s{seed}_{mode}' for kind in KINDS for seed in a.SEEDS for mode in ['fixed050','validation']]
    fits=[];curves=[];thresholds=[];pairs=[];events=[];counters=[];selection_rows=[];mlp_exact={}
    for fold_index,fold in enumerate(plan['folds']):
        test=fold['test'];val=np.flatnonzero(np.isin(os,fold['validation']));outer=np.flatnonzero(os==test)
        iou_cutoff,sweep=reference.choose_threshold(ob[val,0],oy[val])
        thresholds.extend(dict(test_scene=test,model='iou',seed='',**q) for q in sweep)
        reference.replay(test,split[test],'F1_reference',None,.5,events,counters)
        reference.replay(test,split[test],'IoU_validation_gate',lambda bb,hh,lll,m:bb[:,0],iou_cutoff,events,counters)
        for method in ['F1_reference','IoU_validation_gate']:
            assert (a.OUT/'MOT17/trackers'/method/'data'/(test+'.txt')).read_bytes()==(a.EXPANDED/'results/MOT17/trackers'/method/'data'/(test+'.txt')).read_bytes()
        for seed in a.SEEDS:
            actual_seed=seed+fold_index*100
            selected,selection=previous.select_training(es,ey,states,tids,fold['training'],actual_seed)
            previous_checkpoint=torch.load(a.EXPANDED/'models'/f'{test}_s{seed}.pt',map_location='cpu',weights_only=True)
            assert selected.tolist()==previous_checkpoint['expanded_train_indices']
            train=selected+n_original
            assert not set(es[selected])&set(fold['validation']+[test])
            selection_rows.extend(dict(test_scene=test,seed=seed,expanded_row=int(i)) for i in selected)
            for kind in KINDS:
                model,scaler,summary,history,sweep=fit(kind,train,val,(b,h,ll,y),actual_seed)
                checkpoint=a.MODELS/f'{test}_{kind}_s{seed}.pt'
                torch.save(dict(kind=kind,state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scaler.items()},
                    cutoff=summary['cutoff'],fold=fold,seed=actual_seed,parameters=summary['parameters'],
                    expanded_train_indices=selected.tolist()),checkpoint)
                saved=torch.load(checkpoint,map_location='cpu',weights_only=True);net=create_model(kind)
                net.load_state_dict(saved['state_dict']);net.eval();sc={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
                with torch.inference_mode():
                    assert torch.allclose(model(*transform(b[val],h[val],ll[val],scaler)),net(*transform(b[val],h[val],ll[val],sc)),atol=1e-6)
                    scores=torch.sigmoid(net(*transform(b[outer],h[outer],ll[outer],sc))).numpy()
                if kind=='mlp':
                    assert all(torch.equal(v,previous_checkpoint['state_dict'][k]) for k,v in model.state_dict().items()),'MLP training did not reproduce'
                    mlp_exact[test+'/'+str(seed)]=True
                fits.append(dict(test_scene=test,model=kind,seed=seed,actual_seed=actual_seed,train_scenes=';'.join(fold['training']),
                    validation_scenes=';'.join(fold['validation']),train_pairs=len(train),train_positive=int(y[train].sum()),
                    validation_pairs=len(val),outer_pairs=len(outer),**selection,**summary,
                    checkpoint_sha256=a.sha(checkpoint),reload_verified=True))
                curves.extend(dict(test_scene=test,model=kind,seed=seed,**q) for q in history)
                thresholds.extend(dict(test_scene=test,model=kind,seed=seed,**q) for q in sweep)
                pairs.extend(dict(sequence=test,model=kind,seed=seed,label=int(label),IoU=float(iou),score=float(score),cutoff=summary['cutoff']) for label,iou,score in zip(y[outer],b[outer,0],scores,strict=True))
                scorer=make_scorer(net,sc)
                for mode,cutoff in [('fixed050',.5),('validation',summary['cutoff'])]:
                    name=f'{kind.upper()}_s{seed}_{mode}'
                    reference.replay(test,split[test],name,scorer,cutoff,events,counters)
                    if kind=='mlp':assert (a.OUT/'MOT17/trackers'/name/'data'/(test+'.txt')).read_bytes()==(a.EXPANDED/'results/MOT17/trackers'/name/'data'/(test+'.txt')).read_bytes()
                print(test,kind.upper(),'seed',seed,'TRAINED / RELOADED / REPLAYED',summary,flush=True)
                a.write(a.OUT/'training_summary.csv',fits);a.write(a.OUT/'training_curves.csv',curves)
    a.write(a.OUT/'training_selection.csv',selection_rows);a.write(a.OUT/'validation_thresholds.csv',thresholds)
    a.write(a.OUT/'outer_pair_predictions.csv',pairs);a.write(a.OUT/'neural_candidate_events.csv',events);a.write(a.OUT/'replay_inventory.csv',counters)
    reference.evaluate(split,methods)
    a.verify();a.c.m.verify_frozen_sources()
    a.save(a.OUT/'checks.json',dict(models_trained=len(fits),architectures=list(KINDS),seeds=3,folds=7,
        all84_weights_changed=all(q['weights_changed'] for q in fits),all84_reloads_verified=all(q['reload_verified'] for q in fits),
        all21_MLP_models_reproduce_previous_weights=mlp_exact,all14_reference_control_exports_exact=True,
        all_architectures_same_train_indices_and_scalers=True,inner_validation_only_selection=True,
        all26_methods_all2652_frames=True,model_frame_rows=26*2652,
        padding_causality_tests=tests,GT_only_offline=True,pristine_holdout=False))


if __name__=='__main__':main()

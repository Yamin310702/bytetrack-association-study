"""Nested scene-split residual regression and inner-only closed-loop gain selection."""
import csv,importlib.util,json,sys
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
import common as a
from residual_tracker import Tracker,Config
from residual_network import ResidualGRU,fit_scaler,transform,predictor


def select_training(scenes,states,tids,allowed,seed):
    rng=np.random.default_rng(seed);pool=np.flatnonzero(np.isin(scenes,allowed));lost=pool[states[pool]=='lost'];active=pool[states[pool]=='tracked']
    groups=defaultdict(list)
    for i in active:groups[(scenes[i],tids[i])].append(i)
    capped=np.array([i for key in sorted(groups) for i in rng.permutation(groups[key])[:5]],int)
    chosen=rng.permutation(capped)[:4*len(lost)];assert len(lost) and len(chosen)
    return np.sort(np.r_[lost,chosen])


def fit(train,val,arrays,seed):
    b,h,ll,y,states=arrays;sc=fit_scaler(b[train],h[train],ll[train]);tb,th,tl=transform(b[train],h[train],ll[train],sc)
    vb,vh,vl=transform(b[val],h[val],ll[val],sc);ty=torch.tensor(y[train],dtype=torch.float32);vy=torch.tensor(y[val],dtype=torch.float32)
    weights=np.zeros(len(train),np.float32)
    for group in ['tracked','lost']:
        mask=states[train]==group;weights[mask]=len(train)/(2*mask.sum())
    weights=torch.from_numpy(weights);torch.manual_seed(seed);model=ResidualGRU();initial={k:v.clone() for k,v in model.state_dict().items()}
    lossfn=nn.SmoothL1Loss(reduction='none');optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    def val_loss():
        model.eval()
        with torch.inference_mode():
            p=model(vb,vh,vl);return float(lossfn(p,vy).mean()+.001*p.square().mean())
    best=val_loss();zero_loss=best;saved={k:v.clone() for k,v in model.state_dict().items()};best_epoch=0;stale=0;history=[];rng=np.random.default_rng(seed)
    for epoch in range(1,151):
        model.train();order=rng.permutation(len(train));total=0.
        for start in range(0,len(order),64):
            ids=torch.tensor(order[start:start+64]);optimizer.zero_grad();p=model(tb[ids],th[ids],tl[ids])
            loss=((lossfn(p,ty[ids]).mean(1)+.001*p.square().mean(1))*weights[ids]).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ids)
        v=val_loss();history.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=v))
        if v<best-1e-6:best=v;saved={k:v.clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=20:break
    changed=any(not torch.equal(initial[k],v) for k,v in model.state_dict().items());assert changed
    model.load_state_dict(saved);model.eval()
    return model,sc,dict(best_epoch=best_epoch,epochs_run=len(history),zero_validation_loss=zero_loss,validation_loss=best,
        optimizer_weights_changed=changed,selected_weights_changed=any(not torch.equal(initial[k],v) for k,v in saved.items())),history


def replay(scene,info,name,predict,gain,root,events=None,counters=None):
    cache=a.SOURCE/'cache'/(scene+'.npz');assert a.sha(cache)==json.loads(cache.with_suffix('.json').read_text())['cache_sha256']
    with np.load(cache) as z:boxes,offsets=z['boxes'],z['offsets']
    tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),predictor=predict,gain=gain,fps=info['fps']);rows=[];count=0
    for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
        for f,tid,x,y,r,b,s in tracker.update(boxes[lo:hi]):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
        count+=len(tracker.corrections)
        if events is not None:events.extend(dict(sequence=scene,variant=name,**q) for q in tracker.corrections)
        tracker.corrections.clear();tracker.events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
    assert tracker.frame==info['validation_frames']
    path=root/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
    a.save(path.with_suffix('.json'),dict(cache_sha256=a.sha(cache),prediction_sha256=a.sha(path),gain=gain))
    if gain==0 or predict is None:
        assert path.read_bytes()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
    if counters is not None:counters.append(dict(sequence=scene,variant=name,frames=tracker.frame,outputs=len(rows),correction_calls=count,gain=gain))
    return path


def inner_metrics(split,root,methods):
    cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,
        BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={s:q['validation_frames'] for s,q in split.items()})
    dataset=cls(cfg);rows=[]
    for method in methods:
        clear={};hota={};identity={}
        for scene in split:
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(method,scene),'pedestrian')
            clear[scene]=metrics[0].eval_sequence(data);hota[scene]=metrics[1].eval_sequence(data);identity[scene]=a.c.c.evaluation.identity_evaluate(data)
        cl=metrics[0].combine_sequences(clear);ho=metrics[1].combine_sequences(hota);ident=metrics[2].combine_sequences(identity)
        rows.append(dict(method=method,IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(ho['HOTA'])),IDSW=int(cl['IDSW']),FP=int(cl['CLR_FP']),FN=int(cl['CLR_FN'])))
    return rows


def main():
    plan=a.verify();assert json.loads((a.HERE/'test_checks.json').read_text())['real_gradient_weight_update']
    check=json.loads((a.OUT/'data_checks.json').read_text());assert check['training_geometry_sha256']==a.sha(a.OUT/'training_geometry.npz')
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.MODELS.mkdir(exist_ok=True)
    with np.load(a.OUT/'training_geometry.npz') as z:b,h,ll,y,scenes,states,tids,frames=[z[k] for k in ['base','history','lengths','targets','scenes','states','track_ids','frames']]
    split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());fits=[];curves=[];gains=[];predictions=[];selection=[];events=[];inventory=[];controls={}
    root=a.OUT/'MOT17/trackers';methods=['F1_reference']+[f'Residual_s{s}_{mode}' for s in a.SEEDS for mode in ['gain1','validation_gain']]
    for fi,fold in enumerate(plan['folds']):
        test=fold['test'];val=np.flatnonzero(np.isin(scenes,fold['validation'])&(states=='lost'));outer=np.flatnonzero((scenes==test)&(states=='lost'))
        assert len(val) and len(outer)
        reference=replay(test,split[test],'F1_reference',None,0,root,counters=inventory)
        zero=replay(test,split[test],'zero_initialized',lambda bb,hh,lll:np.zeros((len(bb),4)),1,a.OUT/'controls')
        assert reference.read_bytes()==zero.read_bytes();controls[test]=True
        for seed in a.SEEDS:
            actual=seed+fi*100;train=select_training(scenes,states,tids,fold['training'],actual)
            assert not set(scenes[train])&set(fold['validation']+[test]);assert not set(train)&set(val)
            selection.extend(dict(test_scene=test,seed=seed,row=int(i)) for i in train)
            model,sc,summary,history=fit(train,val,(b,h,ll,y,states),actual)
            path=a.MODELS/f'{test}_s{seed}.pt';torch.save(dict(state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in sc.items()},fold=fold,seed=actual,train_indices=train.tolist(),parameters=2244),path)
            saved=torch.load(path,map_location='cpu',weights_only=True);net=ResidualGRU();net.load_state_dict(saved['state_dict']);net.eval();sc2={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
            with torch.inference_mode():assert torch.allclose(model(*transform(b[val],h[val],ll[val],sc)),net(*transform(b[val],h[val],ll[val],sc2)),atol=1e-6)
            pred=predictor(net,sc2);p=pred(b[outer],h[outer],ll[outer])
            for idx,residual in zip(outer,p,strict=True):
                predictions.append(dict(sequence=test,seed=seed,frame=int(frames[idx]),sample_row=int(idx),zero_SmoothL1=float(nn.functional.smooth_l1_loss(torch.zeros(4),torch.tensor(y[idx]))),learned_SmoothL1=float(nn.functional.smooth_l1_loss(torch.tensor(residual),torch.tensor(y[idx])))))
            innerroot=a.OUT/'inner_validation'/f'{test}_s{seed}'/'trackers';names=[f'gain{g:g}' for g in a.GAINS]
            for gain,name in zip(a.GAINS,names,strict=True):
                for scene in fold['validation']:replay(scene,split[scene],name,pred,gain,innerroot)
            rows=inner_metrics({s:split[s] for s in fold['validation']},innerroot,names)
            for q,g in zip(rows,a.GAINS,strict=True):q['gain']=g
            best=max(rows,key=lambda q:(q['IDF1'],q['HOTA'],-q['IDSW'],-q['gain']));gain=best['gain']
            gains.extend(dict(test_scene=test,seed=seed,selected=q['gain']==gain,**q) for q in rows)
            saved['selected_gain']=gain;torch.save(saved,path)
            fits.append(dict(test_scene=test,seed=seed,actual_seed=actual,train_samples=len(train),train_lost=int((states[train]=='lost').sum()),validation_lost=len(val),outer_lost=len(outer),selected_gain=gain,**summary,checkpoint_sha256=a.sha(path),reload_verified=True))
            curves.extend(dict(test_scene=test,seed=seed,**q) for q in history)
            for mode,g in [('gain1',1.),('validation_gain',gain)]:replay(test,split[test],f'Residual_s{seed}_{mode}',pred,g,root,events,inventory)
            a.write(a.OUT/'training_summary.csv',fits);a.write(a.OUT/'training_curves.csv',curves);a.write(a.OUT/'validation_gains.csv',gains)
            print(test,'seed',seed,'trained/reloaded/test replayed',summary,'gain',gain,flush=True)
    a.write(a.OUT/'training_selection.csv',selection);a.write(a.OUT/'outer_regression.csv',predictions);a.write(a.OUT/'correction_events.csv',events);a.write(a.OUT/'replay_inventory.csv',inventory)
    spec=importlib.util.spec_from_file_location('residual_reference_eval',a.STUDY/'mlp_matching/train.py');module=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(a.STUDY/'mlp_matching'));spec.loader.exec_module(module);module.a=a;module.evaluate(split,methods)
    a.verify();a.c.m.verify_frozen_sources()
    a.save(a.OUT/'checks.json',dict(models_trained=len(fits),all21_optimizer_weights_changed=all(q['optimizer_weights_changed'] for q in fits),
        selected_zero_checkpoints=sum(q['best_epoch']==0 for q in fits),all_checkpoint_reloads_verified=True,all7_real_zero_controls_exact=controls,
        all7_methods_all2652_frames=True,model_frame_rows=7*2652,inner_only_gain_selection=True,GT_offline_only=True,pristine_holdout=False))


if __name__=='__main__':main()

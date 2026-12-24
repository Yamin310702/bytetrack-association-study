"""Train 21 actual MLPs, nested scene separation, then closed-loop OOF tracking."""
import csv,hashlib,json
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
import common as a
from network import PairMLP,fit_scaler,transform,make_scorer
from neural_tracker import Tracker,Config


def choose_threshold(scores,y):
    rows=[]
    for cutoff in a.THRESHOLDS:
        yes=scores>=cutoff;tp=int((yes&(y==1)).sum());fp=int((yes&(y==0)).sum());fn=int((~yes&(y==1)).sum())
        f=.0 if tp==0 else 1.25*tp/(1.25*tp+.25*fn+fp)
        rows.append(dict(threshold=cutoff,TP=tp,FP=fp,FN=fn,F05=f))
    return max(rows,key=lambda q:(q['F05'],q['threshold']))['threshold'],rows


def fit(train,val,arrays,seed):
    b,h,ll,y=arrays;assert set(y[train])=={0,1},'Training fold lacks a class'
    scaler=fit_scaler(b[train],h[train],ll[train])
    tb,th,tl=transform(b[train],h[train],ll[train],scaler);vb,vh,vl=transform(b[val],h[val],ll[val],scaler)
    train_y=torch.tensor(y[train],dtype=torch.float32);val_y=torch.tensor(y[val],dtype=torch.float32)
    torch.manual_seed(seed);model=PairMLP();initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    pos=int(y[train].sum());neg=len(train)-pos;weight=float(np.clip(neg/pos,.2,20))
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight));val_fn=nn.BCEWithLogitsLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    rng=np.random.default_rng(seed);best=float('inf');saved=None;stale=0;history=[];best_epoch=0
    for epoch in range(1,151):
        model.train();order=rng.permutation(len(train));total=0.
        for start in range(0,len(order),64):
            ids=torch.tensor(order[start:start+64]);optimizer.zero_grad()
            loss=loss_fn(model(tb[ids],th[ids],tl[ids]),train_y[ids]);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval()
        with torch.inference_mode():v=float(val_fn(model(vb,vh,vl),val_y))
        history.append(dict(epoch=epoch,train_weighted_BCE=total/len(train),validation_BCE=v))
        if v<best-1e-6:
            best=v;saved={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=20:break
    model.load_state_dict(saved);model.eval()
    with torch.inference_mode():scores=torch.sigmoid(model(vb,vh,vl)).numpy().copy()
    cutoff,sweep=choose_threshold(scores,y[val])
    assert any(not torch.equal(initial[k],v) for k,v in model.state_dict().items())
    return model,scaler,dict(best_epoch=best_epoch,epochs_run=len(history),validation_BCE=best,
        cutoff=cutoff,pos_weight=weight,weights_changed=True,parameters=sum(p.numel() for p in model.parameters())),history,sweep


def replay(scene,info,method,scorer,cutoff,events,counters):
    cache=a.SOURCE/'cache'/(scene+'.npz');meta=json.loads(cache.with_suffix('.json').read_text())
    assert a.sha(cache)==meta['cache_sha256']
    with np.load(cache) as f:boxes,offsets=f['boxes'].copy(),f['offsets'].copy()
    frozen=boxes.copy();t=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),pair_scorer=scorer,
        score_threshold=cutoff,fps=info['fps']);rows=[];count=Counter()
    for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        for f,tid,x,y,r,b,s in t.update(boxes[start:end]):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
        for q in t.neural_candidates:
            count['candidates']+=1;count['passed']+=int(q['passed']);count['rejected']+=int(not q['passed'])
            events.append(dict(sequence=scene,variant=method,cutoff=cutoff,
                **{k:v for k,v in q.items() if k!='history_frames'}))
        t.neural_candidates.clear();t.geometry_audit.clear();t.events.clear();t.recovery_candidates.clear()
    assert np.array_equal(boxes,frozen)
    path=a.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
    a.save(path.with_suffix('.json'),dict(cache_sha256=a.sha(cache),prediction_sha256=a.sha(path),cutoff=cutoff))
    if method=='F1_reference':
        assert path.read_bytes()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
    counters.append(dict(sequence=scene,variant=method,frames=info['validation_frames'],outputs=len(rows),**count))


def main():
    plan=a.verify();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    a.MODELS.mkdir(exist_ok=True)
    checks=json.loads((a.OUT/'data_checks.json').read_text());assert checks['training_pairs_sha256']==a.sha(a.OUT/'training_pairs.npz')
    with np.load(a.OUT/'training_pairs.npz') as f:b,h,ll,y,scenes=[f[k] for k in ['base','history','lengths','labels','scenes']]
    split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
    methods=['F1_reference','IoU_validation_gate']+[f'MLP_s{s}_{mode}' for s in a.SEEDS for mode in ['fixed050','validation']]
    fit_rows=[];curves=[];thresholds=[];pair_rows=[];events=[];counters=[]
    for fold_index,fold in enumerate(plan['folds']):
        test=fold['test'];train=np.flatnonzero(np.isin(scenes,fold['training']));val=np.flatnonzero(np.isin(scenes,fold['validation']));outer=np.flatnonzero(scenes==test)
        assert not set(train)&set(val) and not set(outer)&(set(train)|set(val))
        assert len(train) and len(val) and len(outer)
        iou_cutoff,sweep=choose_threshold(b[val,0],y[val])
        thresholds.extend(dict(test_scene=test,method='IoU_validation_gate',**q) for q in sweep)
        replay(test,split[test],'F1_reference',None,.5,events,counters)
        replay(test,split[test],'IoU_validation_gate',lambda bb,hh,lll,m:bb[:,0],iou_cutoff,events,counters)
        for seed in a.SEEDS:
            actual_seed=seed+fold_index*100
            model,scaler,summary,history,sweep=fit(train,val,(b,h,ll,y),actual_seed)
            checkpoint=a.MODELS/f'{test}_s{seed}.pt'
            torch.save(dict(state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scaler.items()},
                cutoff=summary['cutoff'],fold=fold,seed=actual_seed,parameters=2209),checkpoint)
            loaded=torch.load(checkpoint,map_location='cpu',weights_only=True);net=PairMLP();net.load_state_dict(loaded['state_dict']);net.eval()
            sc={k:np.array(v,np.float32) for k,v in loaded['scaler'].items()}
            with torch.inference_mode():
                original=model(*transform(b[val],h[val],ll[val],scaler))
                reloaded=net(*transform(b[val],h[val],ll[val],sc))
                assert torch.allclose(original,reloaded,atol=1e-6)
                scores=torch.sigmoid(net(*transform(b[outer],h[outer],ll[outer],sc))).numpy()
            pair_rows.extend(dict(sequence=test,seed=seed,label=int(label),IoU=float(iou),score=float(s),cutoff=summary['cutoff']) for label,iou,s in zip(y[outer],b[outer,0],scores,strict=True))
            fit_rows.append(dict(test_scene=test,seed=seed,actual_seed=actual_seed,train_scenes=';'.join(fold['training']),
                validation_scenes=';'.join(fold['validation']),train_pairs=len(train),train_positive=int(y[train].sum()),
                validation_pairs=len(val),validation_positive=int(y[val].sum()),outer_pairs=len(outer),
                **summary,checkpoint_sha256=a.sha(checkpoint),reload_verified=True))
            curves.extend(dict(test_scene=test,seed=seed,**q) for q in history)
            thresholds.extend(dict(test_scene=test,method=f'MLP_s{seed}',**q) for q in sweep)
            scorer=make_scorer(net,sc)
            for mode,cutoff in [('fixed050',.5),('validation',summary['cutoff'])]:
                replay(test,split[test],f'MLP_s{seed}_{mode}',scorer,cutoff,events,counters)
            print(test,'seed',seed,'trained/reloaded/replayed',summary,flush=True)
        a.write(a.OUT/'training_summary.csv',fit_rows);a.write(a.OUT/'training_curves.csv',curves)
    a.write(a.OUT/'validation_thresholds.csv',thresholds);a.write(a.OUT/'outer_pair_predictions.csv',pair_rows)
    a.write(a.OUT/'neural_candidate_events.csv',events);a.write(a.OUT/'replay_inventory.csv',counters)
    evaluate(split,methods)
    a.verify();a.c.m.verify_frozen_sources()
    a.save(a.OUT/'checks.json',dict(trained_MLP_checkpoints=len(fit_rows),all21_weights_changed=all(q['weights_changed'] for q in fit_rows),
        all21_checkpoint_reloads_verified=all(q['reload_verified'] for q in fit_rows),all7_F1_exports_exact=True,
        train_validation_test_scenes_disjoint=True,scaler_train_scenes_only=True,outer_test_not_used_for_early_stop_or_threshold=True,
        GT_only_offline=True,same_proposal_rule_and_Hungarian_IoU_objective=True,
        all8_methods_all2652_frames=True,parameters=2209,seed_count=3,GRU_trained=False,
        pristine_holdout=False,original_core_sources_unchanged=True))


def evaluate(split,methods):
    cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),
        TRACKERS_FOLDER=str(a.OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',
        SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()})
    ds=cls(cfg);rows=[];frame_rows=[];switches=[]
    original={(q['sequence'],q['variant']):q for q in a.read(a.STUDY/'results/metrics.csv')}
    for method in methods:
        result={m.get_name():{} for m in metrics}
        for scene,info in split.items():
            path=a.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');md=json.loads(path.with_suffix('.json').read_text())
            assert a.sha(path)==md['prediction_sha256'] and a.sha(a.SOURCE/'cache'/(scene+'.npz'))==md['cache_sha256']
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');hits=defaultdict(dict)
            metrics[0].observe_match=lambda f,t,g,v,sw:hits[int(f)].__setitem__(int(g),(int(t),float(v),bool(sw)))
            result['CLEAR'][scene]=metrics[0].eval_sequence(data)
            result['HOTA'][scene]=metrics[1].eval_sequence(data)
            result['Identity'][scene]=a.c.c.evaluation.identity_evaluate(data)
            totals=Counter();last={}
            for frame in range(1,info['validation_frames']+1):
                tp=len(hits[frame]);fn=len(data['gt_ids'][frame-1])-tp;fp=len(data['tracker_ids'][frame-1])-tp;ids=sum(q[2] for q in hits[frame].values())
                frame_rows.append(dict(sequence=scene,variant=method,frame=frame,TP=tp,FN=fn,FP=fp,IDSW=ids));totals.update(FP=fp,FN=fn,IDSW=ids)
                for gid,(tid,ov,sw) in hits[frame].items():
                    if sw:switches.append(dict(sequence=scene,variant=method,frame=frame,original_frame=info['first_original_frame']+frame-1,
                        gt_id=gid,previous_track_id=last[gid][0],new_track_id=tid,matched_output_gap=frame-last[gid][1]-1,box_GT_IoU=ov))
                    last[gid]=(tid,frame)
            for k,j in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert totals[k]==int(result['CLEAR'][scene][j])
        for m in metrics:result[m.get_name()]['COMBINED_SEQ']=m.combine_sequences(result[m.get_name()])
        for scene in list(split)+['COMBINED_SEQ']:
            clear,hota,ident=[result[n][scene] for n in ['CLEAR','HOTA','Identity']]
            row=dict(sequence=scene,variant=method,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),
                IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),IDTP=int(ident['IDTP']),IDFP=int(ident['IDFP']),IDFN=int(ident['IDFN']))
            if method=='F1_reference':
                for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(row[k]-float(original[scene,'F1_lost_size_hold'][k]))<1e-8
            rows.append(row)
        print(method,'whole-scene metrics complete',flush=True)
    a.write(a.OUT/'metrics.csv',rows);combined=[q for q in rows if q['sequence']=='COMBINED_SEQ']
    a.write(a.OUT/'combined_metrics.csv',combined);a.write(a.OUT/'frame_audit.csv',frame_rows);a.write(a.OUT/'IDSW_events.csv',switches)
    assert len(frame_rows)==2652*len(methods)
    for q in combined:print(q,flush=True)


if __name__=='__main__':main()

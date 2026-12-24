"""Prespecified nested scene splits: train MLP/GRU and evaluate closed-loop OOF tracking."""
import copy,csv,json,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import runtime as n
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';MODELS=HERE/'models';c=n.c
SEED=20261124;MAX_EPOCHS=200;PATIENCE=30;THRESHOLDS=(.5,.6,.7,.8,.9,.95)
METHODS=('none','iou_cardinal','iou_lap050','iou_tuned','mlp','gru')
def choose_threshold(scores,y):
    candidates=[]
    for t in THRESHOLDS:
        yes=scores>=t;tp=int(np.sum(yes&(y==1)));fp=int(np.sum(yes&(y==0)));fn=int(np.sum(~yes&(y==1)))
        f=.0 if tp==0 else 1.25*tp/(1.25*tp+.25*fn+fp)
        candidates.append(dict(threshold=t,TP=tp,FP=fp,FN=fn,F05=f))
    # Fixed tie-break: higher threshold, no reference to outer-test results.
    best=max(candidates,key=lambda q:(q['F05'],q['threshold']))
    return best['threshold'],candidates

def fit(kind,train,val,arrays,seed):
    b,h,lengths,y=arrays;scaler=n.fit_scaler(b[train],h[train],lengths[train]);tb,th,tl=n.transform(b[train],h[train],lengths[train],scaler);vb,vh,vl=n.transform(b[val],h[val],lengths[val],scaler)
    train_y=torch.from_numpy(y[train].astype(np.float32));val_y=torch.from_numpy(y[val].astype(np.float32))
    assert len(np.unique(y[train]))==2 and len(np.unique(y[val]))==2,'A fold has only one training/validation class'
    torch.manual_seed(seed);model=n.MLP() if kind=='mlp' else n.GRU();initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    positive=int(y[train].sum());negative=len(train)-positive
    weight=float(np.clip(negative/positive,.2,20.));criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight));val_loss=nn.BCEWithLogitsLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    rng=np.random.default_rng(seed);best=float('inf');best_state=None;best_epoch=0;stale=0;history=[]
    for epoch in range(1,MAX_EPOCHS+1):
        model.train();order=rng.permutation(len(train));total=0.
        for start in range(0,len(train),64):
            ids=torch.from_numpy(order[start:start+64]);optimizer.zero_grad();prediction=model(tb[ids],th[ids],tl[ids]);loss=criterion(prediction,train_y[ids]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval()
        with torch.inference_mode():vloss=float(val_loss(model(vb,vh,vl),val_y))
        history.append(dict(epoch=epoch,weighted_train_BCE=total/len(train),unweighted_validation_BCE=vloss))
        if vloss<best-1e-6:best=vloss;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=PATIENCE:break
    model.load_state_dict(best_state);model.eval()
    with torch.inference_mode():scores=torch.sigmoid(model(vb,vh,vl)).numpy().copy()
    threshold,sweep=choose_threshold(scores,y[val]);changed=any(not torch.equal(initial[k],v) for k,v in model.state_dict().items());assert changed
    return model,scaler,dict(best_epoch=best_epoch,epochs_run=len(history),best_validation_BCE=best,threshold=threshold,pos_weight=weight,parameters=sum(p.numel() for p in model.parameters()),weights_changed=True,validation_score_min=float(scores.min()),validation_score_max=float(scores.max())),history,sweep

def main():
    started=time.time();cv2.setNumThreads(2);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);OUT.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True);c.m.verify_frozen_sources()
    with np.load(OUT/'training_pairs.npz') as f:b,h,lengths,y,pair_scenes=f['base'],f['history'],f['lengths'],f['labels'],f['scenes']
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());scenes=list(split);folds=[]
    for k,test in enumerate(scenes):
        val=[scenes[(k+1)%7],scenes[(k+2)%7]];train=[s for s in scenes if s!=test and s not in val]
        assert len(train)==4 and not set(train)&set(val) and test not in train+val
        folds.append(dict(test=test,validation=val,training=train))
    plan=dict(date='2026-11-24',scope='Small-data exploratory learned association pilot: same previously inspected MOT17 half-validation windows, 2652 frames. 517 conservative labels, not an unseen benchmark.',
      outer_folds=folds,split='Leave-one-scene-out outer test. Next two scenes cyclically are inner validation; remaining four train. No outer-test labels/features used for scaler, optimization, early stopping or thresholds. All scenes were inspected during earlier research; this is not prospective independent validation.',
      methods=METHODS,network={'mlp':'Same 15 current-pair features plus flattened five-step 6D observed history and padding mask ->32 ReLU->16 ReLU->1 logit, 2177 parameters','gru':'Same five-step 6D observed history -> one-layer GRU hidden16; concatenate same 15 pair features ->16 ReLU->1 logit, 1681 parameters'},
      labels='No-recovery rollout only, every export reproduces control. Source owner must be the GT matched at the track last observed frame, with >=2 consistent recent CLEAR matches (last five). Multiple valid GT support and ignored-GT overlap excluded. Unique supported GT same owner=1; other/no supported valid GT=0. These are conservative benchmark-association labels, not perfect physical identity.',
      runtime='No GT/future input. Only lost leftover-low pair scorer changes. Same detector, cxcywh Kalman Q/R, high matching, birth .70, first-frame activation, low .10 / IoU .50, one-second lost eligibility, raw geometry. Learned methods and IoU LAP controls share cost-limited LAP assignment. IoU_cardinal is the earlier broad recovery reference.',
      training=dict(seed=SEED,max_epochs=MAX_EPOCHS,patience=PATIENCE,batch_size=64,optimizer='AdamW',learning_rate=.001,weight_decay=.001,positive_weight='negative/positive training count clipped .2..20',early_stop='Unweighted validation BCE; fixed patience, no outer-test selection',thresholds=THRESHOLDS,threshold_choice='Max validation-pair F0.5; ties higher threshold. IoU_tuned uses same validation pairs and criterion. Validation pair F-score is not closed-loop tracking performance.'),
      scaler='Fit on training scenes only. History mean/std use valid observed steps only. Normalized values clipped [-10,10]; padding zero; GRU uses packed sequences, MLP includes mask.',
      caution='Small data; severe scene imbalance; collection under no-recovery policy can differ from learned closed-loop states. Sigmoid is an association score, not a calibrated same-person probability. Cross-fitted folds share training scenes; bootstrap intervals cannot prove generalization or novelty.',
      feature_names=dict(current=n.BASE_NAMES,history=n.HIST_NAMES),source_sha256={str(p):c.m.study.sha256(p) for p in [Path(__file__),HERE/'runtime.py',HERE/'prepare.py',OUT/'training_pairs.npz',c.m.PROJECT/'tracker.py',c.c.BASE/'identity_safe.py']},torch_version=torch.__version__)
    c.m.study.save_json(OUT/'plan.json',plan)
    fit_rows=[];curves=[];threshold_rows=[];pair_predictions=[];pred_checks={};events=[];counters=[]
    for fold_index,fold in enumerate(folds):
        test=fold['test'];train=np.flatnonzero(np.isin(pair_scenes,fold['training']));val=np.flatnonzero(np.isin(pair_scenes,fold['validation']));outer=np.flatnonzero(pair_scenes==test)
        assert not set(train)&set(val) and not set(outer)&set(train) and not set(outer)&set(val)
        networks={};scalers={};cutoffs={};iou_cutoff,iou_sweep=choose_threshold(b[val,0],y[val]);cutoffs['iou_tuned']=iou_cutoff
        threshold_rows.extend(dict(fold=test,method='iou_tuned',**q) for q in iou_sweep)
        for model_index,kind in enumerate(['mlp','gru']):
            model,scaler,summary,history,sweep=fit(kind,train,val,(b,h,lengths,y),SEED+fold_index*100+model_index)
            checkpoint=MODELS/(test+'_'+kind+'.pt')
            torch.save(dict(kind=kind,state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scaler.items()},threshold=summary['threshold'],training_scenes=fold['training'],validation_scenes=fold['validation'],outer_test_scene=test,feature_names=n.BASE_NAMES,history_names=n.HIST_NAMES,seed=SEED+fold_index*100+model_index),checkpoint)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True);loaded=n.MLP() if kind=='mlp' else n.GRU();loaded.load_state_dict(saved['state_dict']);loaded.eval();loaded_scaler={k:np.array(v,dtype=np.float32) for k,v in saved['scaler'].items()}
            with torch.inference_mode():
                aa=n.transform(b[train[:8]],h[train[:8]],lengths[train[:8]],scaler);bb=n.transform(b[train[:8]],h[train[:8]],lengths[train[:8]],loaded_scaler);assert torch.allclose(model(*aa),loaded(*bb),atol=1e-6)
                test_scores=torch.sigmoid(loaded(*n.transform(b[outer],h[outer],lengths[outer],loaded_scaler))).numpy().copy()
            pair_predictions.extend(dict(sequence=test,model=kind,label=int(label),score=float(score),threshold=summary['threshold']) for label,score in zip(y[outer],test_scores,strict=True))
            fit_rows.append(dict(test_scene=test,model=kind,training_scenes=';'.join(fold['training']),validation_scenes=';'.join(fold['validation']),train_pairs=len(train),train_positive=int(y[train].sum()),validation_pairs=len(val),validation_positive=int(y[val].sum()),test_pairs=len(outer),**summary,checkpoint_sha256=c.m.study.sha256(checkpoint),checkpoint_reload_exact=True))
            curves.extend(dict(test_scene=test,model=kind,**q) for q in history);threshold_rows.extend(dict(fold=test,method=kind,**q) for q in sweep)
            networks[kind]=loaded;scalers[kind]=loaded_scaler;cutoffs[kind]=summary['threshold']
            print(test,kind,'trained',summary,flush=True)
        info=split[test];cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(test+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        for method in METHODS:
            threshold=cutoffs.get(method,.5);mod,t=n.learned_tracker(info['fps'],method,networks.get(method),scalers.get(method),threshold)
            rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]])
                assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
                for q in obs:
                    l,top,rr,bb=q.detection.xyxy;rows.append([frame,q.track_id,l,top,rr-l,bb-top,q.detection.score,-1,-1,-1])
            path=OUT/'MOT17/trackers'/method/'data'/(test+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(cache),outer_test_scene=test,model_threshold=threshold))
            if method in ('none','iou_cardinal'):
                ref=n.r.OUT/'MOT17/trackers'/('control' if method=='none' else 'buffer_iou')/'data'/(test+'.txt');assert path.read_bytes()==ref.read_bytes(),(test,method);pred_checks[test+'/'+method]=True
            if hasattr(t,'neural_events'):
                events.extend(dict(sequence=test,variant=method,threshold=threshold,**q) for q in t.neural_events);counters.append(dict(sequence=test,variant=method,threshold=threshold,**t.neural_counts))
        print(test,'six OOF variants replayed; two controls exact',flush=True)
        c.c.write(OUT/'training_summary.csv',fit_rows);c.c.write(OUT/'training_curves.csv',curves);c.c.write(OUT/'validation_thresholds.csv',threshold_rows)
    c.c.write(OUT/'outer_pair_predictions.csv',pair_predictions);c.c.write(OUT/'selected_recoveries.csv',events);c.c.write(OUT/'recovery_counters.csv',counters)
    infos=[dict(name=s,frames=v['validation_frames'],fps=v['fps']) for s,v in split.items()];work=c.OUT/'inputs/mot_ablation_pipeline';c.m.VARIANTS=METHODS
    rows=c.c.evaluation.evaluate(OUT,'MOT17',work,infos);c.c.write(OUT/'metrics.csv',rows);combined=[q for q in rows if q['sequence']=='COMBINED_SEQ'];c.c.write(OUT/'combined_metrics.csv',combined)
    c.m.verify_frozen_sources();c.m.study.save_json(OUT/'checks.json',dict(all_14_reference_controls_exact=pred_checks,models_trained=14,checkpoint_reloads_exact=True,scene_splits_disjoint=True,no_outer_test_in_scaler_training_thresholds=True,GT_only_offline_labels=True,model_inputs_only_current_and_past=True,unique_outputs=True,audited_identity=True,original_sources_unchanged=True,elapsed_seconds=time.time()-started,metric_rows=len(rows)))
    for q in combined:print(q,flush=True)
if __name__=='__main__':main()

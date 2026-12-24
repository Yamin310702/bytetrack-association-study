"""Seven-fold expanded-graph MLP test with matched controls and frozen-model diagnostic."""
import csv,importlib.util,json,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
import runtime030 as e
n=e.n;c=e.c;HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';MODELS=HERE/'models'
spec=importlib.util.spec_from_file_location('frozen_neural_trainer030',ROOT/'neural_recovery_study/run.py');trainer=importlib.util.module_from_spec(spec);sys.modules[spec.name]=trainer;spec.loader.exec_module(trainer)
METHODS=('none','iou030_cardinal','iou030_lap','iou030_tuned','frozen_mlp030','mlp030','mlp050_replay')
def read(p):return list(csv.DictReader(p.open()))
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);started=time.time();OUT.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True);c.m.verify_frozen_sources()
    oldplan=json.loads((ROOT/'neural_recovery_study/results/plan.json').read_text());folds=oldplan['outer_folds'];split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    with np.load(OUT/'training_pairs.npz') as f:b,h,lengths,y,scenes=f['base'],f['history'],f['lengths'],f['labels'],f['scenes']
    assert len(y)==1038
    c.m.study.save_json(OUT/'plan.json',dict(date='2026-11-24',scope='Exploratory broader candidate graph .30 instead of .50; same inspected seven MOT17 half-validation windows /2652 frames. Gate choice motivated by prior ALL-scene diagnostic; outer folds do not erase that development-selection bias.',
      folds=folds,methods=METHODS,fixed='Same detector, source frames, active-low IoU .50, high-stage fusion/LAP, birth .70, first-frame activation, Kalman Q/R/state, one-second retention and raw output geometry. ONLY lost-recovery graph/scorer change.',
      model='Same MLP architecture2177 parameters, same 15 current features and five-observation6D history, same causal normalization. Row/column ambiguity context is computed within the respective candidate graph, so expanded graph also changes those two features.',
      data='1038 conservatively labeled pairs under exact no-recovery rollout;454 positive/584 negative. Same label rules and ambiguity exclusions as the517-pair .50 dataset. No extra GT runtime inputs.',
      training='Exactly prior AdamW lr=.001 weight_decay=.001 batch64 max200 early-stop validation BCE patience30 and seed20261124+100*fold. Train/val/test scenes unchanged. New score grid .30/.40/.50/.60/.70/.80/.90/.95 used for BOTH new MLP and IoU_tuned; validation pair F0.5, ties higher cutoff. No outer-test metric used for selection.',
      controls={'none':'No recovery, archived output must match','iou030_cardinal':'Expanded IoU .30, previous cardinality-first objective','iou030_lap':'Expanded .30 with cost-limited LAP, threshold .30','iou030_tuned':'Expanded .30 with same LAP; threshold chosen on validation labels','frozen_mlp030':'Old .50-trained fold checkpoint/scaler/cutoff used on .30 graph; an out-of-distribution exposure diagnostic, no retraining','mlp030':'New MLP trained on .30 graph; threshold selected on inner validation only','mlp050_replay':'Old .50 model on original .50 graph; archived output must match'},
      interpretation='New-vs-old MLP changes graph/context, training examples and validation cutoff. Do not attribute combined changes solely to learning. Matched .30 IoU controls assess whether neural scoring helps at the same broad gate.',
      source_sha256={str(p):c.m.study.sha256(p) for p in [Path(__file__),HERE/'runtime030.py',OUT/'training_pairs.npz',ROOT/'neural_recovery_study/runtime.py',ROOT/'neural_recovery_study/run.py',c.m.PROJECT/'tracker.py']}))
    summary=[];curves=[];sweeps=[];pairrows=[];events=[];counters=[];exact={}
    oldsumm=read(ROOT/'neural_recovery_study/results/training_summary.csv')
    for i,fold in enumerate(folds):
        test=fold['test'];tr=np.flatnonzero(np.isin(scenes,fold['training']));va=np.flatnonzero(np.isin(scenes,fold['validation']));te=np.flatnonzero(scenes==test)
        assert not set(tr)&set(va) and not set(tr)&set(te) and not set(va)&set(te)
        model,scaler,fit,curve,_=trainer.fit('mlp',tr,va,(b,h,lengths,y),20261124+100*i)
        with torch.inference_mode():vs=torch.sigmoid(model(*n.transform(b[va],h[va],lengths[va],scaler))).numpy().copy()
        cutoff,sweep=e.choose(vs,y[va]);fit['threshold']=cutoff;iou_cutoff,iou_sweep=e.choose(b[va,0],y[va])
        ck=MODELS/(test+'_mlp030.pt');torch.save(dict(kind='mlp',state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scaler.items()},threshold=cutoff,training_scenes=fold['training'],validation_scenes=fold['validation'],outer_test_scene=test,candidate_IoU=.30,seed=20261124+100*i),ck)
        saved=torch.load(ck,map_location='cpu',weights_only=True);new=n.MLP();new.load_state_dict(saved['state_dict']);new.eval();new_scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()}
        with torch.inference_mode():assert torch.allclose(model(*n.transform(b[va],h[va],lengths[va],scaler)),new(*n.transform(b[va],h[va],lengths[va],new_scale)),atol=1e-6)
        oldpath=ROOT/'neural_recovery_study/models'/(test+'_mlp.pt');oldmeta=next(q for q in oldsumm if q['test_scene']==test and q['model']=='mlp');assert c.m.study.sha256(oldpath)==oldmeta['checkpoint_sha256']
        old=torch.load(oldpath,map_location='cpu',weights_only=True);assert old['outer_test_scene']==test and old['training_scenes']==fold['training'] and old['validation_scenes']==fold['validation']
        frozen=n.MLP();frozen.load_state_dict(old['state_dict']);frozen.eval();frozen_scale={k:np.asarray(v,dtype=np.float32) for k,v in old['scaler'].items()}
        summary.append(dict(test_scene=test,training_scenes=';'.join(fold['training']),validation_scenes=';'.join(fold['validation']),train_pairs=len(tr),train_positive=int(y[tr].sum()),validation_pairs=len(va),validation_positive=int(y[va].sum()),test_pairs=len(te),**fit,iou_tuned_threshold=iou_cutoff,checkpoint_sha256=c.m.study.sha256(ck)))
        curves.extend(dict(test_scene=test,**q) for q in curve);sweeps.extend(dict(test_scene=test,method='mlp030',**q) for q in sweep);sweeps.extend(dict(test_scene=test,method='iou030_tuned',**q) for q in iou_sweep)
        with torch.inference_mode():outer_scores=torch.sigmoid(new(*n.transform(b[te],h[te],lengths[te],new_scale))).numpy().copy()
        pairrows.extend(dict(sequence=test,label=int(v),score=float(s),threshold=cutoff) for v,s in zip(y[te],outer_scores,strict=True))
        info=split[test];cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(test+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        for method in METHODS:
            selected_model=new if method=='mlp030' else frozen if method in ('frozen_mlp030','mlp050_replay') else None
            selected_scale=new_scale if method=='mlp030' else frozen_scale if method in ('frozen_mlp030','mlp050_replay') else None
            threshold=cutoff if method=='mlp030' else old['threshold'] if method in ('frozen_mlp030','mlp050_replay') else iou_cutoff if method=='iou030_tuned' else .3
            mod,t=e.create(info['fps'],method,selected_model,selected_scale,threshold);rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]])
                assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
                for q in obs:
                    left,top,right,bottom=q.detection.xyxy;rows.append([frame,q.track_id,left,top,right-left,bottom-top,q.detection.score,-1,-1,-1])
            path=OUT/'MOT17/trackers'/method/'data'/(test+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(cache),outer_test_scene=test,threshold=threshold))
            if method in ('none','mlp050_replay'):
                ref=ROOT/'neural_recovery_study/results/MOT17/trackers'/('none' if method=='none' else 'mlp')/'data'/(test+'.txt');assert path.read_bytes()==ref.read_bytes(),(test,method);exact[test+'/'+method]=True
            if hasattr(t,'audit_events'):
                events.extend(dict(sequence=test,variant=method,threshold=threshold,**q) for q in t.audit_events);counters.append(dict(sequence=test,variant=method,threshold=threshold,**t.audit_counts))
        c.c.write(OUT/'training_summary.csv',summary);c.c.write(OUT/'training_curves.csv',curves);c.c.write(OUT/'validation_thresholds.csv',sweeps)
        print(test,'MLP .30 trained, seven variants tracked, two controls byte-exact',flush=True)
    c.c.write(OUT/'outer_pair_predictions.csv',pairrows);c.c.write(OUT/'selected_recoveries.csv',events);c.c.write(OUT/'recovery_counters.csv',counters)
    c.m.VARIANTS=METHODS;infos=[dict(name=s,frames=q['validation_frames'],fps=q['fps']) for s,q in split.items()]
    metrics=c.c.evaluation.evaluate(OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',infos);c.c.write(OUT/'metrics.csv',metrics);combined=[q for q in metrics if q['sequence']=='COMBINED_SEQ'];c.c.write(OUT/'combined_metrics.csv',combined)
    for q in oldsumm:
        path=ROOT/'neural_recovery_study/models'/(q['test_scene']+'_'+q['model']+'.pt');assert c.m.study.sha256(path)==q['checkpoint_sha256']
    c.m.verify_frozen_sources();c.m.study.save_json(OUT/'checks.json',dict(all_14_controls_byte_exact=exact,models_trained=7,original_14_models_unchanged=True,disjoint_scene_folds=True,checkpoint_reload_verified=True,GT_offline_only=True,causal_features=True,unique_outputs=True,audited_identity=True,metric_rows=len(metrics),elapsed_seconds=time.time()-started,original_tracker_unchanged=True))
    for q in combined:print(q,flush=True)
if __name__=='__main__':main()

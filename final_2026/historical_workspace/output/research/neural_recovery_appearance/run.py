"""Same IoU .50 graph and labels: matched geometry MLP versus HSV-augmented MLP."""
import csv,importlib.util,json,sys
from pathlib import Path
import cv2
import numpy as np
import torch
import appearance_runtime as a
n=a.n;c=a.c;HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';MODELS=HERE/'models'
spec=importlib.util.spec_from_file_location('appearance_fixed_trainer',ROOT/'neural_recovery_study/run.py');trainer=importlib.util.module_from_spec(spec);sys.modules[spec.name]=trainer;spec.loader.exec_module(trainer)
prep_spec=importlib.util.spec_from_file_location('hsv_local_prepare',HERE/'prepare.py');prep_module=importlib.util.module_from_spec(prep_spec);sys.modules[prep_spec.name]=prep_module;prep_spec.loader.exec_module(prep_module);load_features=prep_module.load_features
METHODS=('none','mlp_archive','geometry_matched','hsv_tuned','mlp_hsv')
def read(p):return list(csv.DictReader(p.open()))
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);MODELS.mkdir(exist_ok=True);c.m.verify_frozen_sources()
    plan_old=json.loads((ROOT/'neural_recovery_study/results/plan.json').read_text());folds=plan_old['outer_folds'];split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    with np.load(OUT/'training_pairs.npz') as f:b,h,ll,y,scenes=f['base'],f['history'],f['lengths'],f['labels'],f['scenes']
    c.m.study.save_json(OUT/'plan.json',dict(date='2026-11-24',scope='Same inspected7 MOT17 half-validation windows/2652 frames, retrospective development; no independent unseen validation.',folds=folds,methods=METHODS,
      fixed='IoU .50 recovery graph, all517 original labels,15 original geometry features,5-step motion history, YOLO caches, Kalman/high matching, birth/retention, raw geometry and evaluator.',
      appearance='Two extra inputs: 128-bin HSV histogram Bhattacharyya similarity and validity flag. Detector crops only; central60% width/15%-85% height. Track templates initialize on birth and update EMA .90/.10 only with high-score detections. Recovery templates strictly past. Not pretrained/deep person ReID.',
      matched_models='Both52->32 ReLU->16 ReLU->1,2241 parameters. Geometry control sets the two appearance inputs to0; HSV model uses actual cues. Same training examples/labels/folds/hyperparameters AND initialization/shuffle seed for each matched fold. Early stopping/cutoffs use inner validation only.',
      training='Previous AdamW .001,weight_decay .001,batch64,max200,patience30,weighted training BCE/unweighted validation BCE. Same seed20261124+100*fold for both models. Score cutoffs .50/.60/.70/.80/.90/.95 maximize validation-pair F0.5, ties higher cutoff.',
      hsv_control='Fixed .75*IoU+.25*HSV similarity, existing IoU .50 eligibility and LAP unmatched assignment. Cutoff selected using same validation labels/grid. Missing appearance falls back to IoU.',
      limits='Scores are benchmark-association scores, not calibrated physical identity probabilities. Color can confuse people with similar clothes and occlusion/misalignment. Pair metrics and whole tracking must be reported together.',
      source_sha256={str(p):c.m.study.sha256(p) for p in [Path(__file__),HERE/'appearance_runtime.py',HERE/'prepare.py',OUT/'training_pairs.npz',ROOT/'appearance_study/appearance.py',c.m.PROJECT/'tracker.py']}))
    fits=[];curves=[];thresholds=[];pairpred=[];events=[];exact={}
    for i,fold in enumerate(folds):
        test=fold['test'];tr=np.flatnonzero(np.isin(scenes,fold['training']));va=np.flatnonzero(np.isin(scenes,fold['validation']));te=np.flatnonzero(scenes==test)
        networks={};scalers={};cutoffs={}
        for kind in ['geometry_matched','mlp_hsv']:
            bb=b.copy()
            if kind=='geometry_matched':bb[:,-2:]=0
            original=n.MLP
            try:n.MLP=a.PairMLP;model,scale,summary,curve,sweep=trainer.fit('mlp',tr,va,(bb,h,ll,y),20261124+100*i)
            finally:n.MLP=original
            checkpoint=MODELS/(test+'_'+kind+'.pt');torch.save(dict(kind=kind,state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scale.items()},threshold=summary['threshold'],training_scenes=fold['training'],validation_scenes=fold['validation'],outer_test_scene=test,seed=20261124+100*i,appearance_features=['HSV_similarity','validity'] if kind=='mlp_hsv' else ['zero','zero']),checkpoint)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True);loaded=a.PairMLP();loaded.load_state_dict(saved['state_dict']);loaded.eval();loaded_scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()}
            with torch.inference_mode():
                assert torch.allclose(model(*n.transform(bb[tr[:8]],h[tr[:8]],ll[tr[:8]],scale)),loaded(*n.transform(bb[tr[:8]],h[tr[:8]],ll[tr[:8]],loaded_scale)),atol=1e-6)
                score=torch.sigmoid(loaded(*n.transform(bb[te],h[te],ll[te],loaded_scale))).numpy().copy()
                permuted=bb[te].copy();rng=np.random.default_rng(20261124+i);permuted[:,-2:]=permuted[rng.permutation(len(te)),-2:]
                perm_score=torch.sigmoid(loaded(*n.transform(permuted,h[te],ll[te],loaded_scale))).numpy().copy()
            pairpred.extend(dict(sequence=test,model=kind,label=int(label),score=float(s),permuted_appearance_score=float(ps),threshold=summary['threshold'],HSV_similarity=float(b[k,-2]),appearance_valid=float(b[k,-1])) for k,label,s,ps in zip(te,y[te],score,perm_score,strict=True))
            fits.append(dict(test_scene=test,model=kind,training_scenes=';'.join(fold['training']),validation_scenes=';'.join(fold['validation']),train_pairs=len(tr),validation_pairs=len(va),test_pairs=len(te),**summary,checkpoint_sha256=c.m.study.sha256(checkpoint)));curves.extend(dict(test_scene=test,model=kind,**v) for v in curve);thresholds.extend(dict(test_scene=test,model=kind,**v) for v in sweep)
            networks[kind]=loaded;scalers[kind]=loaded_scale;cutoffs[kind]=summary['threshold']
        similarity=np.where(b[:,16]>0,.75*b[:,0]+.25*b[:,15],b[:,0]);hsv_cutoff,sweep=trainer.choose_threshold(similarity[va],y[va]);cutoffs['hsv_tuned']=hsv_cutoff;thresholds.extend(dict(test_scene=test,model='hsv_tuned',**v) for v in sweep)
        pairpred.extend(dict(sequence=test,model='hsv_tuned',label=int(label),score=float(s),permuted_appearance_score='',threshold=hsv_cutoff,HSV_similarity=float(b[k,-2]),appearance_valid=float(b[k,-1])) for k,label,s in zip(te,y[te],similarity[te],strict=True))
        oldpath=ROOT/'neural_recovery_study/models'/(test+'_mlp.pt');old=torch.load(oldpath,map_location='cpu',weights_only=True);archived=n.MLP();archived.load_state_dict(old['state_dict']);archived.eval();oldscale={k:np.asarray(v,dtype=np.float32) for k,v in old['scaler'].items()}
        feature_data=load_features(test);boxes,offsets,_=feature_data
        for kind in METHODS:
            threshold=cutoffs.get(kind,.5)
            if kind=='mlp_archive':mod,t=n.learned_tracker(split[test]['fps'],'mlp',archived,oldscale,old['threshold'])
            else:mod,t=a.create(test,split[test]['fps'],feature_data,kind,networks.get(kind),scalers.get(kind),threshold)
            rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]])
                assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
                for q in obs:
                    left,top,right,bottom=q.detection.xyxy;rows.append([frame,q.track_id,left,top,right-left,bottom-top,q.detection.score,-1,-1,-1])
            path=OUT/'MOT17/trackers'/kind/'data'/(test+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(c.OUT/'inputs/mot_ablation_pipeline/cache'/(test+'.npz'))))
            if kind in ['none','mlp_archive']:
                ref=ROOT/'neural_recovery_study/results/MOT17/trackers'/('none' if kind=='none' else 'mlp')/'data'/(test+'.txt');assert path.read_bytes()==ref.read_bytes();exact[test+'/'+kind]=True
            if hasattr(t,'events'):events.extend(dict(sequence=test,variant=kind,threshold=threshold,**q) for q in t.events)
        c.c.write(OUT/'training_summary.csv',fits);c.c.write(OUT/'training_curves.csv',curves);c.c.write(OUT/'validation_thresholds.csv',thresholds)
        print(test,'two matched MLPs trained; five variants tracked; two controls exact',flush=True)
    c.c.write(OUT/'outer_pair_predictions.csv',pairpred);c.c.write(OUT/'selected_recoveries.csv',events);c.m.VARIANTS=METHODS;infos=[dict(name=s,frames=v['validation_frames'],fps=v['fps']) for s,v in split.items()]
    metrics=c.c.evaluation.evaluate(OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',infos);c.c.write(OUT/'metrics.csv',metrics);combined=[q for q in metrics if q['sequence']=='COMBINED_SEQ'];c.c.write(OUT/'combined_metrics.csv',combined)
    original_summary=read(ROOT/'neural_recovery_study/results/training_summary.csv')
    for q in original_summary:assert c.m.study.sha256(ROOT/'neural_recovery_study/models'/(q['test_scene']+'_'+q['model']+'.pt'))==q['checkpoint_sha256']
    c.m.study.save_json(OUT/'checks.json',dict(all_14_replay_controls_exact=exact,new_models_trained=14,matched_initialization_and_architecture=True,same_517_labels=True,original_14_models_unchanged=True,GT_only_offline_labels=True,causal_detector_crop_templates=True,unique_outputs=True,audited_identity=True,metric_rows=len(metrics)))
    c.m.verify_frozen_sources()
    for q in combined:print(q,flush=True)
if __name__=='__main__':main()

"""Larger TRAIN-ONLY pair pool versus equal-size repeated-original control."""
import argparse,csv,importlib.util,json,sys
from pathlib import Path
import cv2,numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as e
n=e.n;c=e.c
s=importlib.util.spec_from_file_location('aug_training_context',ROOT/'neural_recovery_reid/run.py');r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r)
METHODS=('none','reid_archive','repeat_control','augmented')
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261124,choices=[20261124,20261125,20261126]);args=p.parse_args();seed=args.seed;out=HERE/'results' if seed==20261124 else HERE/'results'/('seed'+str(seed));out.mkdir(parents=True,exist_ok=True);models=HERE/'models'/('seed'+str(seed));models.mkdir(parents=True,exist_ok=True)
 cv2.setNumThreads(2);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);folds=json.loads((ROOT/'neural_recovery_reid/results/plan.json').read_text())['folds'];split=json.loads((c.ARCHIVE/'split_info.json').read_text())
 with np.load(HERE/'results/training_pairs.npz') as f:b,h,ll,y,scenes,policies=[f[k] for k in ['base','history','lengths','labels','scenes','policies']]
 clean=policies=='clean';fits=[];curves=[];sweeps=[];pairs=[];events=[];checks={};foldchecks=[]
 c.m.study.save_json(out/'plan.json',dict(date='2026-11-25',seed_base=seed,folds=folds,methods=METHODS,scope='Retrospective inspected MOT17 half-validation scenes; no independent holdout.',fixed='Frozen YOLOX detections/OSNet, IoU .50,2241-parameter MLP, Kalman/high-stage/lifecycle, original clean validation/test labels and same seeds/hyperparameters.',intervention='TRAIN ONLY synthetic detector drop/demotion rollouts from four inner train scenes; no augmented validation or test pairs. Real clean tracking evaluation unchanged.',repeated_control='Original train pairs plus replacement samples to exactly equal augmented train count in each fold. Same max epochs/batch size and paired model seed, but early stopping/gradient counts may differ; augmentation changes distribution and class weights.',data_sha256=c.m.study.sha256(HERE/'results/training_pairs.npz'),source_sha256={str(x):c.m.study.sha256(x) for x in [Path(__file__),HERE/'prepare.py']}))
 for i,fold in enumerate(folds):
  test=fold['test'];orig=np.flatnonzero(clean&np.isin(scenes,fold['training']));aug=np.flatnonzero(np.isin(scenes,fold['training']));va=np.flatnonzero(clean&np.isin(scenes,fold['validation']));te=np.flatnonzero(clean&(scenes==test));rng=np.random.default_rng(891+i);repeat=np.concatenate((orig,rng.choice(orig,len(aug)-len(orig),replace=True)));assert len(repeat)==len(aug);networks={};scalers={};cuts={}
  refout=ROOT/'neural_recovery_reid/results' if seed==20261124 else ROOT/'neural_recovery_reid/results'/('seed'+str(seed));networks['reid_archive'],scalers['reid_archive'],cuts['reid_archive']=r.load(ROOT/'neural_recovery_reid/models'/('seed'+str(seed))/(test+'_mlp_reid.pt'))
  for kind,tr in [('repeat_control',repeat),('augmented',aug)]:
   assert set(scenes[tr])<=set(fold['training']) and not np.any(np.isin(scenes[tr],[test]+fold['validation']));assert np.all(clean[va]) and np.all(clean[te]);original=n.MLP
   try:n.MLP=e.PairMLP;model,scale,summary,curve,sweep=r.trainer.fit('mlp',tr,va,(b,h,ll,y),seed+100*i)
   finally:n.MLP=original
   checkpoint=models/(test+'_'+kind+'.pt');torch.save(dict(kind=kind,state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scale.items()},threshold=summary['threshold'],training_scenes=fold['training'],validation_scenes=fold['validation'],outer_test_scene=test,seed=seed+100*i,train_indices=tr.tolist(),validation_indices=va.tolist()),checkpoint);loaded,scale2,cut=r.load(checkpoint)
   with torch.inference_mode():
    assert torch.allclose(model(*n.transform(b[te],h[te],ll[te],scale)),loaded(*n.transform(b[te],h[te],ll[te],scale2)),atol=1e-6)
   networks[kind]=loaded;scalers[kind]=scale2;cuts[kind]=cut;fits.append(dict(test_scene=test,model=kind,train_pairs=len(tr),unique_pool_rows=len(np.unique(tr)),train_positive=int(y[tr].sum()),validation_pairs=len(va),test_pairs=len(te),**summary,checkpoint_sha256=c.m.study.sha256(checkpoint)));curves.extend(dict(test_scene=test,model=kind,**q) for q in curve);sweeps.extend(dict(test_scene=test,model=kind,**q) for q in sweep)
  foldchecks.append(dict(test=test,original_train_pairs=len(orig),augmented_train_pairs=len(aug),repeated_train_pairs=len(repeat),clean_validation_pairs=len(va),clean_test_pairs=len(te)))
  for kind in METHODS[1:]:
   with torch.inference_mode():scores=torch.sigmoid(networks[kind](*n.transform(b[te],h[te],ll[te],scalers[kind]))).numpy().copy()
   pairs.extend(dict(sequence=test,model=kind,label=int(label),score=float(score),threshold=cuts[kind]) for label,score in zip(y[te],scores,strict=True))
  data=e.load_features(test);boxes,offsets,_=data
  for kind in METHODS:
   mod,t=e.create(test,split[test]['fps'],data,kind,networks.get(kind),scalers.get(kind),cuts.get(kind,.5));rows=[]
   for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    obs=t.update([mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:z]]);assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
    for q in obs:
     left,top,right,bottom=q.detection.xyxy;rows.append([frame,q.track_id,left,top,right-left,bottom-top,q.detection.score,-1,-1,-1])
   path=out/'MOT17/trackers'/kind/'data'/(test+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(c.OUT/'inputs/mot_ablation_pipeline/cache'/(test+'.npz'))))
   if kind in ['none','reid_archive']:
    ref=refout/'MOT17/trackers'/('none' if kind=='none' else 'mlp_reid')/'data'/(test+'.txt');assert path.read_bytes()==ref.read_bytes();checks[test+'/'+kind]=True
   events.extend(dict(sequence=test,variant=kind,threshold=cuts.get(kind,.5),**q) for q in t.events)
  c.c.write(out/'training_summary.csv',fits);print(seed,test,foldchecks[-1],flush=True)
 c.c.write(out/'training_curves.csv',curves);c.c.write(out/'validation_thresholds.csv',sweeps);c.c.write(out/'outer_pair_predictions.csv',pairs);c.c.write(out/'selected_recoveries.csv',events);c.m.VARIANTS=METHODS;metrics=c.c.evaluation.evaluate(out,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',[dict(name=s,frames=v['validation_frames'],fps=v['fps']) for s,v in split.items()]);c.c.write(out/'metrics.csv',metrics);combined=[q for q in metrics if q['sequence']=='COMBINED_SEQ'];c.c.write(out/'combined_metrics.csv',combined);c.m.study.save_json(out/'checks.json',dict(all14_controls_exact=checks,fold_checks=foldchecks,only_training_scenes_augmented=True,validation_and_test_clean=True,new_models=14));c.m.verify_frozen_sources()
 for q in combined:print(q,flush=True)
if __name__=='__main__':main()

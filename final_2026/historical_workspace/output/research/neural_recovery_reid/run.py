"""Frozen OSNet / same-full-crop HSV at fixed .50 IoU, paired seeds and folds."""
import argparse,csv,importlib.util,json,sys
from pathlib import Path
import cv2,numpy as np,torch
import reid_runtime as e
n=e.n;c=e.c;HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
METHODS=('none','geometry_matched','hsv_central_archive','hsv_full','reid_tuned','mlp_reid')
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
trainer=module('reid_training_base',ROOT/'neural_recovery_study/run.py')
oldprep=module('reid_central_loader',ROOT/'neural_recovery_appearance/prepare.py')
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=True);m=e.PairMLP();m.load_state_dict(d['state_dict']);m.eval();return m,{k:np.asarray(v,dtype=np.float32) for k,v in d['scaler'].items()},d['threshold']
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261124,choices=[20261124,20261125,20261126]);args=p.parse_args();seed=args.seed
 out=HERE/'results' if seed==20261124 else HERE/'results'/('seed'+str(seed));models=HERE/'models'/('seed'+str(seed));out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True)
 cv2.setNumThreads(2);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);c.m.verify_frozen_sources()
 folds=json.loads((ROOT/'neural_recovery_study/results/plan.json').read_text())['outer_folds'];split=json.loads((c.ARCHIVE/'split_info.json').read_text());datasets={}
 for descriptor in ['reid','hsv_full']:
  with np.load(HERE/'results'/('training_pairs_'+descriptor+'.npz')) as f:datasets[descriptor]=tuple(f[k] for k in ['base','history','lengths','labels','scenes'])
 b,h,ll,y,scenes=datasets['reid'];fits=[];curves=[];thresholds=[];pairpred=[];events=[];exact={}
 c.m.study.save_json(out/'plan.json',dict(date='2026-11-25',seed_base=seed,folds=folds,methods=METHODS,scope='Retrospective seven inspected MOT17 half-validation windows,2652 frames; no independent holdout.',fixed='IoU .50 graph, original517 labels,15 geometry features,5-step history, detector/Kalman/high stage/lifecycle/evaluator.',encoder='Frozen pretrained OSNet x0.25 MSMT17 combineall;512D L2-normalized, full detector crop; never fine-tuned on MOT.',full_crop_control='HSV-full and OSNet use identical clipped detector crops. Central HSV archival row differs in crop; do not attribute that comparison only to encoder.',models='52->32->16->1,2241 parameters. Own MLP; fixed prior AdamW/early stopping/validation F0.5 threshold protocol. Same seed/folds/labels across models; geometry and central HSV checkpoints reused exactly.',thresholds='IoU gate .50 is fixed; learned score cutoff separately chosen on inner validation from .50/.60/.70/.80/.90/.95.',seeds='All three fixed seeds reported, no best-seed selection.',source_sha256={str(x):c.m.study.sha256(x) for x in [Path(__file__),HERE/'reid_runtime.py',HERE/'prepare.py',HERE/'encoder.py']},encoder_provenance=json.loads((HERE/'results/encoder_provenance.json').read_text())))
 for i,fold in enumerate(folds):
  test=fold['test'];tr=np.flatnonzero(np.isin(scenes,fold['training']));va=np.flatnonzero(np.isin(scenes,fold['validation']));te=np.flatnonzero(scenes==test);networks={};scalers={};cutoffs={}
  oldroot=ROOT/'neural_recovery_appearance';oldmodels=oldroot/'models' if seed==20261124 else oldroot/'models'/('seed'+str(seed));oldout=oldroot/'results' if seed==20261124 else oldroot/'results'/('seed'+str(seed))
  for kind,archive in [('geometry_matched','geometry_matched'),('hsv_central_archive','mlp_hsv')]:networks[kind],scalers[kind],cutoffs[kind]=load(oldmodels/(test+'_'+archive+'.pt'))
  for kind,descriptor in [('hsv_full','hsv_full'),('mlp_reid','reid')]:
   bb,hh,lengths,labels,_=datasets[descriptor];original=n.MLP
   try:n.MLP=e.PairMLP;model,scale,summary,curve,sweep=trainer.fit('mlp',tr,va,(bb,hh,lengths,labels),seed+100*i)
   finally:n.MLP=original
   checkpoint=models/(test+'_'+kind+'.pt');torch.save(dict(kind=kind,state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scale.items()},threshold=summary['threshold'],training_scenes=fold['training'],validation_scenes=fold['validation'],outer_test_scene=test,seed=seed+100*i,descriptor=descriptor),checkpoint)
   loaded,scale2,cut=load(checkpoint)
   with torch.inference_mode():assert torch.allclose(model(*n.transform(bb[tr[:8]],hh[tr[:8]],lengths[tr[:8]],scale)),loaded(*n.transform(bb[tr[:8]],hh[tr[:8]],lengths[tr[:8]],scale2)),atol=1e-6)
   networks[kind]=loaded;scalers[kind]=scale2;cutoffs[kind]=cut;fits.append(dict(test_scene=test,model=kind,training_scenes=';'.join(fold['training']),validation_scenes=';'.join(fold['validation']),train_pairs=len(tr),validation_pairs=len(va),test_pairs=len(te),**summary,checkpoint_sha256=c.m.study.sha256(checkpoint)));curves.extend(dict(test_scene=test,model=kind,**q) for q in curve);thresholds.extend(dict(test_scene=test,model=kind,**q) for q in sweep)
  sim=np.where(b[:,-1]>0,.75*b[:,0]+.25*b[:,-2],b[:,0]);cutoffs['reid_tuned'],sweep=trainer.choose_threshold(sim[va],y[va]);thresholds.extend(dict(test_scene=test,model='reid_tuned',**q) for q in sweep)
  with np.load(oldroot/'results/training_pairs.npz') as f:oldb=f['base']
  for kind in METHODS[1:]:
   bb=datasets['hsv_full'][0] if kind=='hsv_full' else oldb if kind=='hsv_central_archive' else b.copy()
   if kind=='geometry_matched':bb[:,-2:]=0
   if kind=='reid_tuned':scores=sim[te]
   else:
    with torch.inference_mode():scores=torch.sigmoid(networks[kind](*n.transform(bb[te],h[te],ll[te],scalers[kind]))).numpy().copy()
   pairpred.extend(dict(sequence=test,model=kind,label=int(label),score=float(s),threshold=cutoffs[kind],appearance_similarity=float(bb[k,-2]),appearance_valid=float(bb[k,-1])) for k,label,s in zip(te,y[te],scores,strict=True))
  data=e.load_features(test);boxes,offsets,_=data
  for kind in METHODS:
   cutoff=cutoffs.get(kind,.5)
   if kind=='hsv_central_archive':mod,t=e.prior.create(test,split[test]['fps'],oldprep.load_features(test),'mlp_hsv',networks[kind],scalers[kind],cutoff)
   else:mod,t=e.create(test,split[test]['fps'],data,kind,networks.get(kind),scalers.get(kind),cutoff)
   rows=[]
   for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]]);assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
    for q in obs:
     left,top,right,bottom=q.detection.xyxy;rows.append([frame,q.track_id,left,top,right-left,bottom-top,q.detection.score,-1,-1,-1])
   path=out/'MOT17/trackers'/kind/'data'/(test+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(c.OUT/'inputs/mot_ablation_pipeline/cache'/(test+'.npz'))))
   if kind in ['none','geometry_matched','hsv_central_archive']:
    archive={'none':'none','geometry_matched':'geometry_matched','hsv_central_archive':'mlp_hsv'}[kind];ref=oldout/'MOT17/trackers'/archive/'data'/(test+'.txt');assert path.read_bytes()==ref.read_bytes(),(test,kind);exact[test+'/'+kind]=True
   events.extend(dict(sequence=test,variant=kind,threshold=cutoff,**q) for q in t.events)
  c.c.write(out/'training_summary.csv',fits);c.c.write(out/'training_curves.csv',curves);c.c.write(out/'validation_thresholds.csv',thresholds);print(seed,test,'two models trained, six variants tracked, three controls exact',flush=True)
 c.c.write(out/'outer_pair_predictions.csv',pairpred);c.c.write(out/'selected_recoveries.csv',events);c.m.VARIANTS=METHODS;infos=[dict(name=s,frames=v['validation_frames'],fps=v['fps']) for s,v in split.items()];metrics=c.c.evaluation.evaluate(out,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',infos);c.c.write(out/'metrics.csv',metrics);combined=[q for q in metrics if q['sequence']=='COMBINED_SEQ'];c.c.write(out/'combined_metrics.csv',combined);c.m.study.save_json(out/'checks.json',dict(all21_controls_exact=exact,new_models=14,same_labels_folds_and_seeds=True,frozen_encoder=True,metric_rows=len(metrics)));c.m.verify_frozen_sources()
 for q in combined:print(q,flush=True)
if __name__=='__main__':main()

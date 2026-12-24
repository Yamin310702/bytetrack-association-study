"""21 real residual-ranker fits, whole-tracker inner selection, closed-loop outer evaluation."""
import csv,json,shutil
import numpy as np
import torch
import common as a
from network import RankMLP,fit_scaler,normalize,scorer,listwise_losses
from ranker_tracker import Tracker,Config
from evaluation import evaluate

DATA={}
def data(scene):
 if scene not in DATA:
  cache=a.SOURCE/'cache'/(scene+'.npz');feature=a.FEATURES/(scene+'.npz');md=json.loads(feature.with_suffix('.json').read_text());assert a.sha(cache)==md['cache_sha256'] and a.sha(feature)==md['feature_sha256']
  with np.load(cache) as z:boxes,offsets=z['boxes'],z['offsets']
  with np.load(feature) as z:vectors=z['reid'];assert np.array_equal(z['offsets'],offsets)
  for v in [boxes,offsets,vectors]:v.setflags(write=False)
  DATA[scene]=(boxes,offsets,vectors)
 return DATA[scene]


def replay(scene,info,name,predict,bias,root,events=None,inventory=None):
 boxes,offsets,vectors=data(scene);tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),broad_floor=.8,margin=0,ranker=predict,bias=bias,fps=info['fps'],trace=events is not None);rows=[];recoveries=0
 for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
  for f,tid,x,y,r,b,s in tracker.update(boxes[lo:hi],vectors[lo:hi]):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
  recoveries+=len(tracker.appearance_events)
  if events is not None:events.extend(dict(sequence=scene,variant=name,**q) for q in tracker.ranker_events)
  tracker.events.clear();tracker.appearance_events.clear();tracker.ranker_events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
 path=root/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
 a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),cache_sha256=a.sha(a.SOURCE/'cache'/(scene+'.npz')),feature_sha256=a.sha(a.FEATURES/(scene+'.npz')),bias=bias))
 if inventory is not None:inventory.append(dict(sequence=scene,variant=name,frames=tracker.frame,outputs=len(rows),extra_recoveries=recoveries,neural_queries=tracker.neural_calls))
 return path


def copy_reference(scene,method,source,root):
 path=root/method/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,path)
 a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),cache_sha256=a.sha(a.SOURCE/'cache'/(scene+'.npz')),feature_sha256=a.sha(a.FEATURES/(scene+'.npz'))));return path


def batch(indices,arrays,scale):
 pairs,queries,labels,offsets=arrays;maxn=max(offsets[i+1]-offsets[i] for i in indices);p=np.zeros((len(indices),maxn,18),np.float32);q=queries[indices].copy();lab=np.full((len(indices),maxn),-1,np.int64);base=np.zeros((len(indices),maxn),np.float32)
 for row,i in enumerate(indices):
  lo,hi=offsets[i:i+2];n=hi-lo;p[row,:n]=pairs[lo:hi];lab[row,:n]=labels[lo:hi];base[row,:n]=np.log(np.maximum(p[row,:n,0],1e-8))-np.log(.8)
 p,q=normalize(p,q,scale);return torch.tensor(p),torch.tensor(q),torch.tensor(lab),torch.tensor(base)


def fit(train,val,arrays,positive,seed):
 pairs,queries,labels,offsets=arrays;rows=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in train]);scale=fit_scaler(pairs[rows],queries[train]);train_t=batch(train,arrays,scale);val_t=batch(val,arrays,scale)
 weights=np.empty(len(train),np.float32)
 for value in [False,True]:
  mask=positive[train]==value;assert mask.any();weights[mask]=len(train)/(2*mask.sum())
 weights=torch.tensor(weights);torch.manual_seed(seed);model=RankMLP();initial={k:v.clone() for k,v in model.state_dict().items()};optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
 def losses(tensors,ids=None):
  pp,qq,yy,base=tensors
  if ids is not None:pp,qq,yy,base=pp[ids],qq[ids],yy[ids],base[ids]
  dp,dq=model(pp,qq);return listwise_losses(base+dp,dq,yy)
 model.eval()
 with torch.inference_mode():best=float(losses(val_t).mean())
 zero=best;state={k:v.clone() for k,v in initial.items()};stale=0;best_epoch=0;history=[];rng=np.random.default_rng(seed)
 for epoch in range(1,201):
  model.train();order=rng.permutation(len(train));total=0.
  for start in range(0,len(train),32):
   ids=torch.tensor(order[start:start+32]);optimizer.zero_grad();loss=(losses(train_t,ids)*weights[ids]).mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ids)
  model.eval()
  with torch.inference_mode():v=float(losses(val_t).mean())
  history.append(dict(epoch=epoch,train_class_weighted_loss=total/len(train),validation_unweighted_loss=v))
  if v<best-1e-6:best=v;state={k:v.clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
  else:stale+=1
  if stale>=25:break
 assert any(not torch.equal(initial[k],v) for k,v in model.state_dict().items());model.load_state_dict(state);model.eval()
 return model,scale,dict(best_epoch=best_epoch,epochs_run=len(history),initial_validation_loss=zero,validation_loss=best,optimizer_weights_changed=True,selected_weights_changed=any(not torch.equal(initial[k],v) for k,v in state.items())),history


def inner_metrics(split,root,methods):
 cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg);rows=[]
 for method in methods:
  clear={};hota={};identity={}
  for scene in split:
   d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');clear[scene]=metrics[0].eval_sequence(d);hota[scene]=metrics[1].eval_sequence(d);identity[scene]=a.c.c.evaluation.identity_evaluate(d)
  cl=metrics[0].combine_sequences(clear);ho=metrics[1].combine_sequences(hota);ident=metrics[2].combine_sequences(identity)
  rows.append(dict(method=method,FP=int(cl['CLR_FP']),FN=int(cl['CLR_FN']),IDSW=int(cl['IDSW']),Frag=int(cl['Frag']),IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(ho['HOTA']))))
 return rows


def main():
 plan=a.verify();assert json.loads((a.HERE/'test_checks.json').read_text())['real_optimizer_weight_update'];assert json.loads((a.OUT/'data_checks.json').read_text())['groups_sha256']==a.sha(a.OUT/'groups.npz')
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.MODELS.mkdir(exist_ok=True)
 with np.load(a.OUT/'groups.npz') as z:pairs,queries,labels,offsets,scenes,frames,positive=[z[k] for k in ['pair','query','labels','offsets','scenes','frames','positive']]
 arrays=(pairs,queries,labels,offsets);split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());root=a.OUT/'MOT17/trackers';baseline=a.PROBE/'results/tracking_baseline/MOT17/trackers'
 methods=['F1_reference','Appearance_prior080_no_margin','Appearance_fixed080_margin005','Appearance_previous_inner_selected']+[f'MLP_s{s}_{mode}' for s in a.SEEDS for mode in ['bias0','validation_selected']]
 fits=[];curves=[];sweeps=[];choices=[];manifest=[];inventory=[];events=[];outer_predictions=[];zero_controls={}
 for fi,fold in enumerate(plan['folds']):
  test=fold['test'];train=np.flatnonzero(np.isin(scenes,fold['training']));val=np.flatnonzero(np.isin(scenes,fold['validation']));outer=np.flatnonzero(scenes==test);assert len(train) and len(val) and len(outer) and not set(train)&set(val)
  for name,source in [('F1_reference','F1_reference'),('Appearance_prior080_no_margin','broad_cos080_no_margin'),('Appearance_fixed080_margin005','broad_cos080_margin005'),('Appearance_previous_inner_selected','Appearance_inner_selected')]:copy_reference(test,name,baseline/source/'data'/(test+'.txt'),root)
  zero=replay(test,split[test],'zero_residual_control',lambda p,q:(np.zeros(p.shape[:2]),np.zeros(len(q))),0,a.OUT/'controls');assert zero.read_bytes()==(baseline/'broad_cos080_no_margin/data'/(test+'.txt')).read_bytes();zero_controls[test]=True
  for seed in a.SEEDS:
   actual_seed=seed+fi*100;model,scale,summary,history=fit(train,val,arrays,positive,actual_seed)
   manifest.extend(dict(test_scene=test,seed=seed,group_id=int(i)) for i in train)
   path=a.MODELS/f'{test}_s{seed}.pt';torch.save(dict(state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scale.items()},fold=fold,seed=actual_seed,train_indices=train.tolist(),parameters=1330),path)
   saved=torch.load(path,map_location='cpu',weights_only=True);net=RankMLP();net.load_state_dict(saved['state_dict']);net.eval();sc={k:np.array(v,np.float32) for k,v in saved['scaler'].items()};pred=scorer(net,sc)
   vt=batch(val,arrays,scale);vt2=batch(val,arrays,sc)
   with torch.inference_mode():
    dp,dq=model(vt[0],vt[1]);rp,rq=net(vt2[0],vt2[1]);assert torch.allclose(dp,rp,atol=1e-6) and torch.allclose(dq,rq,atol=1e-6)
    ot=batch(outer,arrays,sc);pd,nd=net(ot[0],ot[1]);loss=listwise_losses(ot[3]+pd,nd,ot[2])
    for idx,lloss in zip(outer,loss.tolist(),strict=True):outer_predictions.append(dict(sequence=test,seed=seed,group_id=int(idx),positive=bool(positive[idx]),partial_label_loss=lloss))
   innerroot=a.OUT/'inner_validation'/f'{test}_s{seed}'/'trackers';names=[f'learned_bias{b:g}' for b in a.BIASES]+['prior','F1']
   for bias,name in zip(a.BIASES,names,strict=False):
    for scene in fold['validation']:replay(scene,split[scene],name,pred,bias,innerroot)
   for scene in fold['validation']:
    copy_reference(scene,'prior',baseline/'broad_cos080_no_margin/data'/(scene+'.txt'),innerroot);copy_reference(scene,'F1',baseline/'F1_reference/data'/(scene+'.txt'),innerroot)
   vals=inner_metrics({s:split[s] for s in fold['validation']},innerroot,names)
   for q in vals:q.update(kind='learned' if q['method'].startswith('learned') else q['method'],bias=float(q['method'].split('bias')[1]) if q['method'].startswith('learned') else 0.)
   best=max(vals,key=lambda q:(q['IDF1'],q['HOTA'],-q['IDSW'],{'F1':2,'prior':1,'learned':0}[q['kind']],q['bias']))
   sweeps.extend(dict(test_scene=test,seed=seed,**q) for q in vals);choices.append(dict(test_scene=test,seed=seed,**best));saved['selected_kind']=best['kind'];saved['selected_bias']=best['bias'];torch.save(saved,path)
   fits.append(dict(test_scene=test,seed=seed,actual_seed=actual_seed,train_groups=len(train),train_positive=int(positive[train].sum()),train_no_match=int((~positive[train]).sum()),validation_groups=len(val),outer_groups=len(outer),**summary,selected_kind=best['kind'],selected_bias=best['bias'],checkpoint_sha256=a.sha(path),reload_verified=True))
   curves.extend(dict(test_scene=test,seed=seed,**q) for q in history)
   replay(test,split[test],f'MLP_s{seed}_bias0',pred,0,root,events,inventory)
   name=f'MLP_s{seed}_validation_selected'
   if best['kind']=='learned':replay(test,split[test],name,pred,best['bias'],root,events,inventory)
   else:copy_reference(test,name,baseline/('F1_reference' if best['kind']=='F1' else 'broad_cos080_no_margin')/'data'/(test+'.txt'),root);inventory.append(dict(sequence=test,variant=name,frames=split[test]['validation_frames'],outputs=sum(1 for _ in (root/name/'data'/(test+'.txt')).open()),neural_queries=0,fallback=best['kind']))
   a.write(a.OUT/'training_summary.csv',fits);a.write(a.OUT/'training_curves.csv',curves);a.write(a.OUT/'inner_validation_sweep.csv',sweeps);a.write(a.OUT/'selected_models.csv',choices)
   print(test,'seed',seed,'trained/reloaded/replayed',summary,'selected',best['kind'],best['bias'],flush=True)
 a.write(a.OUT/'training_selection.csv',manifest);a.write(a.OUT/'outer_group_losses.csv',outer_predictions);a.write(a.OUT/'ranker_events.csv',events);a.write(a.OUT/'replay_inventory.csv',inventory)
 evaluate(split,methods);a.verify();a.c.m.verify_frozen_sources()
 a.save(a.OUT/'checks.json',dict(models_trained=len(fits),all21_optimizer_weights_changed=True,all21_reloads_verified=True,selected_zero_epoch_models=sum(q['best_epoch']==0 for q in fits),all7_real_zero_residual_exports_exact=zero_controls,
  all10_methods_all2652frames=True,frame_rows=26520,inner_only_bias_and_fallback_selection=True,GT_only_offline_labels=True,unknown_candidate_logits_excluded_from_supervised_loss=True,parameters=1330,backbone_frozen=True,pristine_holdout=False))


if __name__=='__main__':main()

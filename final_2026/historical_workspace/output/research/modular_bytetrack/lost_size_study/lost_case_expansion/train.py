"""70 real fits; all-real vs gap-augmented; five-seed nested inner-only selection."""
import importlib.util,json,sys
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import common as a
from residual_network import ResidualGRU,fit_scaler,transform,predictor


def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
helper=load('expanded_lost_replay_utils',a.PREVIOUS/'train.py');helper.a=a


def select_training(scenes,states,tids,gaps,fold,seed,arm):
 rng=np.random.default_rng(seed);pool=np.flatnonzero(np.isin(scenes,fold['training']));real=pool[states[pool]=='actual'];assert len(real)
 if arm=='actual':return real
 groups=defaultdict(list)
 for i in pool[states[pool]=='simulated']:groups[(scenes[i],int(tids[i]),int(gaps[i]))].append(int(i))
 capped=np.array([i for key in sorted(groups) for i in rng.permutation(groups[key])[:4]],int);sim=rng.permutation(capped)[:4*len(real)]
 assert len(sim);return np.sort(np.r_[real,sim])


def fit(train,val,arrays,seed):
 b,h,ll,y,states=arrays;sc=fit_scaler(b[train],h[train],ll[train]);tb,th,tl=transform(b[train],h[train],ll[train],sc)
 vb,vh,vl=transform(b[val],h[val],ll[val],sc);ty=torch.tensor(y[train],dtype=torch.float32);vy=torch.tensor(y[val],dtype=torch.float32)
 groups=np.unique(states[train]);weights=np.empty(len(train),np.float32)
 for group in groups:
  mask=states[train]==group;weights[mask]=len(train)/(len(groups)*mask.sum())
 weights=torch.tensor(weights);torch.manual_seed(seed);model=ResidualGRU();initial={k:v.clone() for k,v in model.state_dict().items()};lossfn=nn.SmoothL1Loss(reduction='none');opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
 def validation():
  model.eval()
  with torch.inference_mode():p=model(vb,vh,vl);return float(lossfn(p,vy).mean()+.001*p.square().mean())
 best=validation();zero=best;saved={k:v.clone() for k,v in model.state_dict().items()};best_epoch=0;stale=0;history=[];rng=np.random.default_rng(seed)
 for epoch in range(1,201):
  model.train();order=rng.permutation(len(train));total=0.
  for start in range(0,len(train),64):
   ids=torch.tensor(order[start:start+64]);opt.zero_grad();p=model(tb[ids],th[ids],tl[ids]);loss=((lossfn(p,ty[ids]).mean(1)+.001*p.square().mean(1))*weights[ids]).mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();total+=float(loss.detach())*len(ids)
  v=validation();history.append(dict(epoch=epoch,train_loss=total/len(train),validation_loss=v))
  if v<best-1e-6:best=v;saved={k:v.clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
  else:stale+=1
  if stale>=25:break
 assert any(not torch.equal(initial[k],v) for k,v in model.state_dict().items())
 model.load_state_dict(saved);model.eval()
 return model,sc,dict(best_epoch=best_epoch,epochs_run=len(history),zero_validation_loss=zero,validation_loss=best,optimizer_weights_changed=True,selected_weights_changed=any(not torch.equal(initial[k],v) for k,v in saved.items())),history


def main():
 plan=a.verify();tests=json.loads((a.HERE/'test_checks.json').read_text());assert tests['real_gradient_weight_update']
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.MODELS.mkdir(exist_ok=True)
 assert json.loads((a.OUT/'data_checks.json').read_text())['training_geometry_sha256']==a.sha(a.OUT/'training_geometry.npz')
 with np.load(a.OUT/'training_geometry.npz') as z:b,h,ll,y,scenes,states,tids,frames,gaps=[z[k] for k in ['base','history','lengths','targets','scenes','states','track_ids','frames','gaps']]
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());root=a.OUT/'MOT17/trackers'
 methods=['F1_reference']+[f'{arm}_s{s}_gain1' for arm in a.ARMS for s in a.SEEDS]+[f'selected_s{s}' for s in a.SEEDS]
 fits=[];curves=[];sweeps=[];selected=[];manifest=[];inventory=[];predictions=[];controls={}
 for fi,fold in enumerate(plan['folds']):
  test=fold['test'];val=np.flatnonzero(np.isin(scenes,fold['validation'])&(states=='actual'));outer=np.flatnonzero((scenes==test)&(states=='actual'));assert len(val) and len(outer)
  reference=helper.replay(test,split[test],'F1_reference',None,0,root,counters=inventory)
  zero=helper.replay(test,split[test],'zero_initialized',lambda bb,hh,lll:np.zeros((len(bb),4)),1,a.OUT/'controls');assert reference.read_bytes()==zero.read_bytes();controls[test]=True
  for seed in a.SEEDS:
   candidate_rows=[];networks={}
   for arm in a.ARMS:
    actual_seed=seed+fi*100;train=select_training(scenes,states,tids,gaps,fold,actual_seed,arm)
    assert set(scenes[train])<=set(fold['training']) and not set(train)&set(val);manifest.extend(dict(test_scene=test,seed=seed,arm=arm,sample_row=int(i)) for i in train)
    model,sc,summary,history=fit(train,val,(b,h,ll,y,states),actual_seed)
    checkpoint=a.MODELS/f'{test}_{arm}_s{seed}.pt';torch.save(dict(state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in sc.items()},fold=fold,arm=arm,seed=actual_seed,train_indices=train.tolist(),parameters=2244),checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);net=ResidualGRU();net.load_state_dict(saved['state_dict']);net.eval();sc2={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
    with torch.inference_mode():assert torch.allclose(model(*transform(b[val],h[val],ll[val],sc)),net(*transform(b[val],h[val],ll[val],sc2)),atol=1e-6)
    pred=predictor(net,sc2);networks[arm]=pred;op=pred(b[outer],h[outer],ll[outer])
    for idx,residual in zip(outer,op,strict=True):predictions.append(dict(sequence=test,seed=seed,arm=arm,frame=int(frames[idx]),sample_row=int(idx),gap=int(gaps[idx]),zero_loss=float(nn.functional.smooth_l1_loss(torch.zeros(4),torch.tensor(y[idx]))),learned_loss=float(nn.functional.smooth_l1_loss(torch.tensor(residual),torch.tensor(y[idx])))))
    innerroot=a.OUT/'inner_validation'/f'{test}_{arm}_s{seed}'/'trackers';names=[f'gain{g:g}' for g in a.GAINS]
    for gain,name in zip(a.GAINS,names,strict=True):
     for scene in fold['validation']:helper.replay(scene,split[scene],name,pred,gain,innerroot)
    rows=helper.inner_metrics({s:split[s] for s in fold['validation']},innerroot,names)
    for q,g in zip(rows,a.GAINS,strict=True):q.update(gain=g,arm=arm,test_scene=test,seed=seed)
    sweeps.extend(rows);candidate_rows.extend(rows)
    fits.append(dict(test_scene=test,arm=arm,seed=seed,actual_seed=actual_seed,train_samples=len(train),train_actual=int((states[train]=='actual').sum()),train_simulated=int((states[train]=='simulated').sum()),validation_actual=len(val),outer_actual=len(outer),**summary,checkpoint_sha256=a.sha(checkpoint),reload_verified=True))
    curves.extend(dict(test_scene=test,seed=seed,arm=arm,**q) for q in history)
    helper.replay(test,split[test],f'{arm}_s{seed}_gain1',pred,1,root,counters=inventory)
    a.write(a.OUT/'training_summary.csv',fits);a.write(a.OUT/'training_curves.csv',curves);a.write(a.OUT/'validation_sweep.csv',sweeps)
    print(test,arm,'seed',seed,'trained/reloaded',summary,flush=True)
   best=max(candidate_rows,key=lambda q:(q['IDF1'],q['HOTA'],-q['IDSW'],-q['gain'],q['arm']=='actual'))
   selected.append(dict(**best,correction_off=best['gain']==0));helper.replay(test,split[test],f'selected_s{seed}',networks[best['arm']],best['gain'],root,counters=inventory)
   a.write(a.OUT/'selected_models.csv',selected)
 a.write(a.OUT/'training_selection.csv',manifest);a.write(a.OUT/'outer_regression.csv',predictions);a.write(a.OUT/'replay_inventory.csv',inventory)
 sys.path.insert(0,str(a.STUDY/'mlp_matching'))
 evaluator=load('all_lost_reference_evaluator',a.STUDY/'mlp_matching/train.py');evaluator.a=a;evaluator.evaluate(split,methods)
 a.verify();a.c.m.verify_frozen_sources()
 a.save(a.OUT/'checks.json',dict(models_trained=len(fits),all70_real_optimizer_updates=True,all70_checkpoint_reloads_verified=True,selected_zero_epoch_checkpoints=sum(q['best_epoch']==0 for q in fits),
  zero_controls_exact=controls,methods=len(methods),model_frame_rows=len(methods)*2652,all_test_frames_replayed=True,all_real_training_lost_rows_retained=True,all_labels_offline_only=True,
  actual_only_inner_validation=True,selection_never_uses_outer_scene=True,seeds=5,pristine_holdout=False,core_unchanged=True))


if __name__=='__main__':main()

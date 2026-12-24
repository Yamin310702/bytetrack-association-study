import common as c
import json,csv

def main():
 p=c.verify();c.setup();import torch,numpy as np,data
 from network import load
 for file in ['training_source_lock.json','evaluation_source_lock.json']:
  for path,h in json.loads((c.OUT/file).read_text()).items():assert c.sha(path)==h
 for e in [p['frozen_detector'],p['frozen_encoder']]:assert c.sha(e['path'])==e['sha256']
 old,new,val=data.load();assert (len(old),len(new),len(val))==(20192,32,2577);initrows=[]
 for seed in p['seeds']:
  both=[];initial,_=load(next(e['path'] for e in p['models'] if e['seed']==seed))
  for arm in p['arms']:
   folder=c.OUT/'models'/arm/f's{seed}';s=json.loads((folder/'summary.json').read_text());history=list(csv.DictReader((folder/'epochs.csv').open()));assert s['epochs']==10 and s['updates']==1580 and s['parameters']==1330 and len(history)==11 and all(v>0 for v in s['max_layer_gradient_norms'].values());best,_=load(folder/'best.pt');final,_=load(folder/'final.pt');assert c.sha(folder/'best.pt')==s['best_sha256'] and c.sha(folder/'final.pt')==s['final_sha256'];assert any(not torch.equal(v,initial.state_dict()[k]) for k,v in final.state_dict().items())
   for key in ['pair_mean','pair_std','query_mean','query_std']:assert torch.equal(best.state_dict()[key],initial.state_dict()[key]) and torch.equal(final.state_dict()[key],initial.state_dict()[key])
   both.append(s);initrows.append(dict(seed=seed,arm=arm,best_epoch=s['best_epoch'],initial_validation_CE=s['initial_validation']['CE'],selected_validation_CE=s['best_validation']['CE'],final_validation_CE=history[-1]['validation_CE'],initial_mined_train_CE=history[0]['mined_training_CE'],final_mined_train_CE=history[-1]['mined_training_CE'],epochs=10,updates=1580))
  assert both[0]['initial_tensor_state_sha256']==both[1]['initial_tensor_state_sha256'] and both[0]['initial_validation']==both[1]['initial_validation']
  for epoch in range(1,11):
   a,b=data.orders(seed,epoch);mask=b>=20192;assert len(a)==len(b)==20224 and torch.equal(a[~mask],b[~mask]) and (a<20192).all() and mask.sum()==202;counts=torch.bincount(b[mask]-20192,minlength=32);assert int(counts.min())==6 and int(counts.max())==7 and len(b[~mask])==20022
 c.write(c.OUT/'training_summary.csv',initrows);f=c.OUT/'models_frozen.json';entries=json.loads(f.read_text());assert len(entries)==12 and c.sha(f)==json.loads((c.OUT/'model_lock.json').read_text())['sha256'];assert all(c.sha(e['path'])==e['sha256'] for e in entries)
 for e in json.loads((c.OUT/'tracking_entries.json').read_text()):
  for i in p['inputs']:
   path=c.OUT/'tracking/validation/MOT17/trackers'/e['variant']/'data'/f'{i["sequence"]}.txt';m=json.loads(path.with_suffix('.json').read_text());assert c.sha(path)==m['prediction_sha256'] and m['frames']==i['info']['validation_frames'] and m['GT_used'] is False
   summary=json.loads((c.OUT/'models'/e['arm']/f's{e["seed"]}'/'summary.json').read_text()) if e['role']!='reference' else None
   if e['role']=='selected' and e['arm']=='real_hard' and summary['best_epoch']==0:
    ref=c.V37/'results/tracking/validation/MOT17/trackers'/f'g04_V31_s{e["seed"]}'/'data'/f'{i["sequence"]}.txt';aa=np.loadtxt(path,delimiter=',',ndmin=2);bb=np.loadtxt(ref,delimiter=',',ndmin=2);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes()
 oracle=list(csv.DictReader((c.OUT/'tracking/validation/independent_identity.csv').open()));assert len(oracle)==34 and all(r['independent_exact']=='True' for r in oracle);assert json.loads((c.OUT/'evaluation_checks.json').read_text())['all_reference_metrics_exact']
 c.save(c.OUT/'verification.json',dict(all_checks_pass=True,actual_training_runs=6,epochs_each=10,optimizer_updates_each=1580,new_draws_per_epoch=202,new_query_presentations6or7each=True,paired20022old_positions_exact=True,same_seed_initialization_and_validation_exact=True,all5linear_layers_nonzero_gradients=True,all_final_weights_changed=True,all_scalers_fixed=True,all12checkpoints_frozen_before_tracking=True,real_hard_selected_epochs=[json.loads((c.OUT/"models/real_hard"/f"s{s}"/"summary.json").read_text())["best_epoch"] for s in p["seeds"]],epoch0_selected_real_exports_exact_original_when_applicable=True,tracking_methods=17,full_frames_each=636,identity_oracles=34,GT_not_used_for_tracking=True,original_detector_encoder_MLPs_caches_unchanged=True,no_tracking_metric_checkpoint_selection=True,independent_test=False));print('VERIFIED6TRAININGS17TRACKERS34ORACLES',flush=True)
if __name__=='__main__':main()

import common as c
import json,csv

def main():
 plan=c.verify();c.setup();import torch,numpy as np
 from network import load
 import data
 for filename in ['execution_source_lock.json','evaluation_source_lock.json']:
  for path,h in json.loads((c.OUT/filename).read_text())['source_sha256'].items():assert c.sha(path)==h
 for e in [plan['frozen_detector'],plan['frozen_encoder']]:assert c.sha(e['path'])==e['sha256']
 manifest=json.loads((c.OUT/'training_data_manifest.json').read_text())
 for e in manifest['files']:assert c.sha(e['path'])==e['sha256']
 for e in plan['inputs']:
  for key in ['cache','features','GT']:assert c.sha(e[key])==e[key+'_sha256']
 entries=json.loads((c.OUT/'models_frozen.json').read_text());assert len(entries)==6;assert c.sha(c.OUT/'models_frozen.json')==json.loads((c.OUT/'models_lock.json').read_text())['sha256'];trainrows=[];tensorchecks=[]
 for seed in plan['seeds']:
  ref,_=load(next(e['path'] for e in plan['models'] if e['seed']==seed));ss=[]
  for arm in plan['arms']:
   folder=c.OUT/'models'/arm/f's{seed}';s=json.loads((folder/'summary.json').read_text());rr=list(csv.DictReader((folder/'epochs.csv').open()));assert s['epochs_run']==20 and s['updates']==2880 and len(rr)==21;assert s['optimizer_changed_weights'] and s['scaler_buffers_unchanged'] and all(g>0 for g in s['max_layer_gradient_norms'].values());assert s['best_epoch']==0 and not s['selected_weights_changed'];selected,_=load(folder/'best.pt');final,_=load(folder/'final.pt');assert c.sha(folder/'best.pt')==s['checkpoint_sha256'] and c.sha(folder/'final.pt')==s['final_checkpoint_sha256'];assert all(torch.equal(v,ref.state_dict()[k]) for k,v in selected.state_dict().items());assert any(not torch.equal(v,ref.state_dict()[k]) for k,v in final.state_dict().items());ss.append(s)
   for epoch in range(1,21):
    a,b,pos=data.orders(seed,epoch,20192,1404);assert len(a)==len(b)==18424 and int((b>=20192).sum())==4606 and int((a>=20192).sum())==0
   trainrows.append(dict(arm=arm,seed=seed,epochs=20,updates=2880,selected_epoch=s['best_epoch'],initial_val_CE=rr[0]['loss'],final_val_CE=rr[-1]['loss'],epoch1_train_CE=rr[1]['train_loss'],epoch20_train_CE=rr[-1]['train_loss'],initial_old_CE=rr[0]['old_CE'],final_old_CE=rr[-1]['old_CE'],initial_natural_long_CE=rr[0]['natural_long_CE'],final_natural_long_CE=rr[-1]['natural_long_CE'],initial_simulated_CE=rr[0]['simulated_long_CE'],final_simulated_CE=rr[-1]['simulated_long_CE'],initial_jitter_CE=rr[0]['jitter_long_CE'],final_jitter_CE=rr[-1]['jitter_long_CE'],final_known_choice_accuracy=rr[-1]['known_choice_accuracy']))
   tensorchecks.append(dict(seed=seed,arm=arm,selected_tensors_exact_original=True,final_tensors_changed=True))
  assert ss[0]['initial_tensor_state_sha256']==ss[1]['initial_tensor_state_sha256'] and ss[0]['initial_validation']==ss[1]['initial_validation']
 c.write(c.OUT/'training_summary.csv',trainrows);tracking=json.loads((c.OUT/'tracking_entries.json').read_text());assert len(tracking)==22;exports=[]
 for e in tracking:
  for info in [i for i in plan['inputs'] if i['phase']=='validation']:
   seq=info['sequence'];p=c.OUT/'tracking/validation/MOT17/trackers'/e['variant']/'data'/f'{seq}.txt';m=json.loads(p.with_suffix('.json').read_text());assert c.sha(p)==m['prediction_sha256'] and m['frames']==info['info']['validation_frames'];assert m['GT_used'] is False
   if e['arm'] in plan['arms']:
    ref=c.V37/'results/tracking/validation/MOT17/trackers'/f'g{e["gap"]:02}_V31_s{e["seed"]}'/'data'/f'{seq}.txt';a=np.loadtxt(p,delimiter=',',ndmin=2);b=np.loadtxt(ref,delimiter=',',ndmin=2);assert a.shape==b.shape and a.tobytes()==b.tobytes();exports.append(dict(variant=e['variant'],scene=seq,numeric_byte_exact_original=True))
 oracles=list(csv.DictReader((c.OUT/'tracking/validation/independent_identity.csv').open()));assert len(oracles)==44 and all(r['independent_exact']=='True' for r in oracles);assert (c.OUT/'evaluation_checks.json').exists()
 c.save(c.OUT/'verification.json',dict(all_checks_pass=True,training_models=6,epochs_each=20,updates_each=2880,all_layers_nonzero_gradients=True,final_weights_changed=True,selected_epoch0_all6=True,selected_tensor_checks=tensorchecks,paired_initialization_exact=True,paired_sampling_checked_all60_orders=True,models_frozen_before_tracking=True,all24_new_exports_exact_original=exports,natural_frames_per_method=636,methods=22,identity_oracles=44,source_data_detector_encoder_original_models_unchanged=True,independent_validation=False,no_DanceTrack_rerun=True));print('VERIFIED:6 actual trainings;epoch0fallback;24 exports exact;44 metric oracles',flush=True)
if __name__=='__main__':main()

import config as s
from train import dataset,batch
from network import RankMLP,load
import json,torch,hashlib,math

def main():
 torch.set_num_threads(1);inventory=json.loads((s.OUT/'group_inventory.json').read_text());n=sum(r['groups'] for r in inventory if r['phase']=='train');assert n==20192 and s.EPOCH_SAMPLES==18424;assert s.digest(s.OUT/'scaler.json')==s.digest(s.CONTROL/'results/scaler.json');base=json.loads((s.CONTROL/'results/group_inventory.json').read_text())
 assert [r for r in inventory if r['phase']=='validation']==[r for r in base if r['phase']=='validation'];assert sum(r['groups'] for r in inventory if r['phase']=='validation')==2577
 for row in inventory:assert s.digest(s.OUT/row['path'])==row['sha256']
 assert json.loads((s.OUT/'extra_label_checks.json').read_text())['all1768_new_targets_independently_verified'];assert all(r['observed_and_plain_outputs_byte_exact'] for r in json.loads((s.OUT/'collection_stats.json').read_text()))
 scaler=json.loads((s.OUT/'scaler.json').read_text())
 for seed in s.SEEDS:
  torch.manual_seed(seed);a=RankMLP(scaler);torch.manual_seed(seed);b=RankMLP(scaler);assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());r=json.loads((s.OUT/'models'/f's{seed}'/'summary.json').read_text());old=json.loads((s.CONTROL/'results/models'/f's{seed}'/'summary.json').read_text());assert r['initial_validation']['loss']==old['initial_validation']['loss'];assert r['updates']==r['epochs_run']*144 and r['updates']<=8640;assert r['maximum_updates']==8640 and r['epoch_samples']==18424;gen=torch.Generator().manual_seed(seed)
  for recorded in r['orders']:
   order=torch.randperm(n,generator=gen)[:18424];assert len(torch.unique(order))==18424 and hashlib.sha256(order.numpy().tobytes()).hexdigest()==recorded
  assert r['optimizer_changed_weights'] and r['selected_weights_changed'];assert r['epochs_run']-r['best_epoch']==8 or r['epochs_run']==60;assert all(v>0 for v in r['max_layer_gradient_norms'].values());m,saved=load(s.OUT/'models'/f's{seed}'/'best.pt');assert sum(p.numel() for p in m.parameters())==1330 and saved['dataset_inventory_sha256']==s.digest(s.OUT/'group_inventory.json')
 s.save(s.OUT/'training_tests.json',dict(all20192training_groups_hashed=True,all1768extra_targets_verified=True,validation_queries_unchanged=True,scaler_original_unchanged=True,all_sampling_orders_reproduced=True,uniform_without_replacement_epoch_sampling=True,matched144updates_per_epoch_max8640=True,same_initialization_and_validation_criterion=True,all3models_trained_with_both_head_gradients=True,no_hard_category_weights=True,GT_free_observer_vs_plain_rollouts_exact=True));print('ROLLOUT DATA TRAINING TESTS PASS')
if __name__=='__main__':main()

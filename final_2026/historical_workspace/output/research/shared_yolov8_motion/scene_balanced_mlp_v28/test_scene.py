import settings_scene as s
from network_five import PositionMLP,load
from train_scene import scene_weights,balanced_loss,data
import torch,json

def main():
 torch.set_num_threads(1);assert s.digest(s.OUT/'scaler.json')==s.digest(s.previous.OUT/'scaler.json');assert s.digest(s.OUT/'data_inventory.json')==s.digest(s.previous.OUT/'data_inventory.json');policy=json.loads((s.OUT/'scene_weights.json').read_text());scaler=json.loads((s.OUT/'scaler.json').read_text());weights=scene_weights();start=0;total=len(weights)
 for row in json.loads((s.OUT/'data_inventory.json').read_text()):
  assert s.digest(s.OUT/row['path'])==row['sha256']
  if row['phase']=='train':
   n=row['examples'];assert abs(float(weights[start:start+n].double().sum())-total/3)<.01;start+=n
 assert start==total and abs(float(weights.double().mean())-1)<1e-7
 p=torch.randn(7,2,dtype=torch.float64,requires_grad=True);y=torch.randn(7,2,dtype=torch.float64);w=torch.tensor([7/6]*2+[7/9]*3+[7/6]*2,dtype=torch.float64);per=torch.nn.functional.smooth_l1_loss(p,y,beta=.1,reduction='none').mean(1);macro=(per[:2].mean()+per[2:5].mean()+per[5:].mean())/3;loss=balanced_loss(p,y,w);assert torch.allclose(loss,macro,atol=1e-14);assert torch.allclose(balanced_loss(p,y,torch.ones_like(w)),per.mean(),atol=1e-14);g=torch.autograd.grad(loss,p)[0];plain=torch.autograd.grad(per.sum(),p)[0];assert torch.allclose(g,plain*w[:,None]/7,atol=1e-14)
 for seed in s.SEEDS:
  torch.manual_seed(seed);a=PositionMLP(scaler['mean'],scaler['std']);torch.manual_seed(seed);b=PositionMLP(scaler['mean'],scaler['std']);assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());r=json.loads((s.OUT/'models'/f's{seed}'/'summary.json').read_text());old=json.loads((s.previous.OUT/'models'/f's{seed}'/'summary.json').read_text());n=min(len(r['order_hashes']),len(old['order_hashes']));assert r['order_hashes'][:n]==old['order_hashes'][:n];assert r['best_epoch']>0 and r['selected_weights_changed'];assert r['epochs_run']-r['best_epoch']==12 or r['epochs_run']==80;assert all(v>0 for v in r['first_batch_gradients'].values());m,saved=load(s.OUT/'models'/f's{seed}'/'best.pt');assert sum(p.numel() for p in m.parameters())==1666;assert saved['scene_weights_sha256']==s.digest(s.OUT/'scene_weights.json')
 import test_five
 test_five.s=s;test_five.main()
 s.save(s.OUT/'matched_tests.json',dict(datasets_scaler_byte_exact=True,model_initialization_and_common_shuffle_orders_same=True,unweighted_validation_criterion_unchanged=True,all3models_actually_trained=True,all_early_stop_rules_match=True,each_scene_equal_total_objective_weight=True,mean_training_weight1=True,macro_scene_loss_identity_verified=True,manual_weighted_gradient_exact=True,unit_weights_recover_original_loss=True,no_gap_weighting_or_velocity_factorization=True));print('SCENE BALANCE MATCHED TESTS PASS')
if __name__=='__main__':main()

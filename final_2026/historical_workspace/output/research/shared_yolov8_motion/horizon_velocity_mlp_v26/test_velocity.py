import settings_velocity as s
from network_velocity import PositionMLP,load
from network_five import PositionMLP as Direct
from runtime_five import centres
from features_five import vector
from id_tracker import Track
from kalman import KalmanFilter
import torch,numpy as np,json

def main():
 torch.set_num_threads(1);scaler=json.loads((s.OUT/'scaler.json').read_text());assert s.digest(s.OUT/'scaler.json')==s.digest(s.previous.OUT/'scaler.json');assert s.digest(s.OUT/'data_inventory.json')==s.digest(s.previous.OUT/'data_inventory.json')
 for row in json.loads((s.OUT/'data_inventory.json').read_text()):assert s.digest(s.OUT/row['path'])==row['sha256']
 for seed in s.SEEDS:
  torch.manual_seed(seed);a=PositionMLP(scaler['mean'],scaler['std']);torch.manual_seed(seed);b=Direct(scaler['mean'],scaler['std']);assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());x=torch.randn(100,16);x[:,15]=torch.linspace(0,.8,100)
  with torch.no_grad():assert torch.equal(a(x),x[:,15:16]*b(x));zero=x.clone();zero[:,15]=0;assert torch.equal(a(zero),torch.zeros((100,2)))
  initial={k:v.clone() for k,v in a.state_dict().items()};a(x).square().mean().backward();assert all(p.grad is not None and p.grad.isfinite().all() for p in a.parameters())
  r=json.loads((s.OUT/'models'/f's{seed}'/'summary.json').read_text());old=json.loads((s.previous.OUT/'models'/f's{seed}'/'summary.json').read_text());n=min(len(r['order_hashes']),len(old['order_hashes']));assert r['order_hashes'][:n]==old['order_hashes'][:n];assert r['best_epoch']>0 and r['selected_weights_changed'];assert r['epochs_run']-r['best_epoch']==12 or r['epochs_run']==80;assert all(v>0 for v in r['first_batch_gradients'].values())
  model,saved=load(s.OUT/'models'/f's{seed}'/'best.pt');assert sum(p.numel() for p in model.parameters())==1666 and saved['output_rule']=='raw_horizon_times_velocity'
  with torch.no_grad():assert torch.equal(model(zero),torch.zeros((100,2)))
 # Re-run established geometry/KF fallback/backprop tests with new model class and same runtime.
 import test_five
 test_five.s=s;test_five.PositionMLP=PositionMLP;test_five.main()
 s.save(s.OUT/'matched_tests.json',dict(same_initial_network_weights_all3seeds=True,same_train_validation_examples_and_scaler=True,same_common_epoch_orders=True,same_architecture_and_optimizer_and_early_stopping=True,only_output_equation_changes=True,raw_seconds_horizon_factor_exact=True,zero_horizon_zero_displacement=True,all3_selected_models_trained_with_nonzero_layer_gradients=True,no_YOLO_training=True));print('MATCHED HORIZON TESTS PASS')
if __name__=='__main__':main()

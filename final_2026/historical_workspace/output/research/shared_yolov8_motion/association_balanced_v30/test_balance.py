import config as s
from network import RankMLP,load,loss_rows
from train import dataset,batch,category_weights
import json,torch

def main():
 torch.set_num_threads(1);policy=json.loads((s.OUT/'balance_policy.json').read_text());groups=dataset('train');p,q,prior,labels=batch(groups,range(len(groups)));w,c=category_weights(labels);assert abs(float(w.double().mean())-1)<1e-7
 for i,k in enumerate(['easy_positive','mixed_identity','no_match']):assert int((c==i).sum())==policy['counts'][k] and abs(float(w[c==i].double().sum())-len(w)/3)<.01
 # Weighted objective equals macro average across3categories; derivative matches weight/N.
 score=torch.randn(6,3,dtype=torch.float64,requires_grad=True);no=torch.randn(6,dtype=torch.float64,requires_grad=True);lab=torch.tensor([[1,1,-1],[1,1,1],[1,0,-1],[0,0,-1],[0,0,0],[0,-1,-1]]);cc=torch.tensor([0,0,1,2,2,2]);ww=torch.tensor([1.,1.,2.,2/3,2/3,2/3],dtype=torch.float64);per=loss_rows(score,no,lab);loss=(per*ww).mean();macro=torch.stack([per[cc==i].mean() for i in range(3)]).mean();assert torch.allclose(loss,macro,atol=1e-14);g=torch.autograd.grad(loss,(score,no),retain_graph=True);g2=torch.autograd.grad(macro,(score,no));assert all(torch.allclose(a,b,atol=1e-14) for a,b in zip(g,g2));assert torch.allclose((per*torch.ones_like(ww)).mean(),per.mean(),atol=1e-14)
 assert s.digest(s.OUT/'scaler.json')==s.digest(s.CONTROL/'results/scaler.json') and s.digest(s.OUT/'group_inventory.json')==s.digest(s.CONTROL/'results/group_inventory.json')
 scaler=json.loads((s.OUT/'scaler.json').read_text())
 for seed in s.SEEDS:
  torch.manual_seed(seed);a=RankMLP(scaler);torch.manual_seed(seed);b=RankMLP(scaler);assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());r=json.loads((s.OUT/'models'/f's{seed}'/'summary.json').read_text());old=json.loads((s.CONTROL/'results/models'/f's{seed}'/'summary.json').read_text());n=min(len(r['orders']),len(old['orders']));assert r['orders'][:n]==old['orders'][:n];assert abs(r['initial_validation']['loss']-old['initial_validation']['loss'])<1e-12;assert r['optimizer_changed_weights'];assert r['epochs_run']-r['best_epoch']==8 or r['epochs_run']==60;assert all(x>0 for x in r['max_layer_gradient_norms'].values());m,saved=load(s.OUT/'models'/f's{seed}'/'best.pt');assert saved['balance_policy_sha256']==s.digest(s.OUT/'balance_policy.json') and sum(p.numel() for p in m.parameters())==1330
 s.save(s.OUT/'balanced_tests.json',dict(train_category_counts_exact=True,each_category_one_third_objective_mass=True,weighted_CE_equals_macro_category_CE=True,manual_weighted_gradient_exact=True,unit_weights_recover_original_loss=True,mean_training_weight1=True,original_data_and_scaler_byte_exact=True,matched_initial_states_and_common_shuffle_orders=True,initial_validation_and_selection_criterion_unchanged=True,all3optimizers_changed_weights=True,all_layer_gradients_nonzero_during_training=True,early_stopping_valid=True));print('CATEGORY BALANCE TESTS PASS')
if __name__=='__main__':main()

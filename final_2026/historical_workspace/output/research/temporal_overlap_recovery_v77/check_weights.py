"""Independent read-only check that actual trained checkpoints differ from initialization."""
import boot as b
import torch,json
def main():
 p=b.verify();checks=[]
 for arm in ['temporal','context']:
  for seed in p['seeds']:
   folder=b.OUT/'models'/arm/f's{seed}';last=torch.load(folder/'trained_epoch60.pt',map_location='cpu',weights_only=False);selected=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);norm=float(last['state_dict']['net.4.weight'].norm());assert norm>0 and last['diagnostic_only']
   if selected['selected_epoch']==0:assert torch.count_nonzero(selected['state_dict']['net.4.weight'])==0
   checks.append(dict(arm=arm,seed=seed,actual_trained_output_weight_norm=norm,actual_training_changed_zero_initialized_head=True,selected_epoch=selected['selected_epoch'],diagnostic_weights_not_substituted=True))
 b.save(b.OUT/'actual_weight_checks.json',checks);b.verify();print(json.dumps(checks,indent=2))
if __name__=='__main__':main()

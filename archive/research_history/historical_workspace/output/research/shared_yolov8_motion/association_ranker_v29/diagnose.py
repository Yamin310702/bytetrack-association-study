import config as s
from network import load,loss_rows
from train import dataset,batch
import torch,numpy as np,json,collections

def main():
 torch.set_num_threads(1);rows=[];arrays={};training=[]
 for phase in ['train','validation']:
  data=dataset(phase);p,q,prior,labels=batch(data,range(len(data)));arrays.update({f'{phase}_'+k:v.numpy() for k,v in dict(pair=p,query=q,prior=prior,labels=labels).items()});cases=[('Appearance',prior,torch.zeros(len(q)))];meta=[]
  for r in json.loads((s.OUT/'group_inventory.json').read_text()):
   if r['phase']==phase:
    z=np.load(s.OUT/r['path']);meta.extend(z['meta'].tolist())
  meta=torch.tensor(meta);assert len(meta)==len(q)
  minimum=torch.where(meta[:,3]==0,torch.tensor(.3),torch.tensor(.5));cases.append(('Geometry',torch.log(p[:,:,2].clamp_min(1e-8)/minimum[:,None]),torch.zeros(len(q))))
  for seed in s.SEEDS:
   m,saved=load(s.OUT/'models'/f's{seed}'/'best.pt')
   with torch.no_grad():dp,dq=m(p,q)
   cases.append((f'MLP_s{seed}',prior+dp,dq));np.savez_compressed(s.OUT/f'numeric_model_s{seed}.npz',**{k:v.numpy() for k,v in m.state_dict().items()})
  for name,score,no in cases:
   arrays[f'{phase}_{name}_score']=score.numpy();arrays[f'{phase}_{name}_no']=no.numpy();pos=(labels==1).any(1);neg=(labels==0).any(1);groups=[('ALL',torch.ones(len(q),dtype=torch.bool)),('positive',pos),('no_match',~pos),('mixed_positive_negative',pos&neg),('same_person_duplicates',(labels==1).sum(1)>1)]+[(f'elapsed{g}',meta[:,4]==g) for g in [1,2,3,4,8]]
   logits=torch.cat([score.masked_fill(labels<0,-1e9),no[:,None]],1);chosen=logits.argmax(1);picked=torch.full((len(q),),-2,dtype=torch.int64);candidate=chosen<labels.shape[1];picked[candidate]=labels[torch.arange(len(q))[candidate],chosen[candidate]];correct=(candidate&(picked==1))|(~candidate&~pos);loss=loss_rows(score,no,labels)
   for subset,mask in groups:
    if not mask.any():continue
    rows.append(dict(phase=phase,model=name,subset=subset,queries=int(mask.sum()),CE=float(loss[mask].double().mean()),correct=int(correct[mask].sum()),accuracy=float(correct[mask].double().mean()),false_accept_no_match=int((mask&~pos&candidate).sum()),miss_positive=int((mask&pos&~candidate).sum()),wrong_person_with_positive=int((mask&pos&candidate&(picked==0)).sum())))
 np.savez_compressed(s.OUT/'query_predictions.npz',**arrays);s.write(s.OUT/'query_metrics.csv',rows)
 for seed in s.SEEDS:
  r=json.loads((s.OUT/'models'/f's{seed}'/'summary.json').read_text());training.append(dict(seed=seed,parameters=r['parameters'],best_epoch=r['best_epoch'],epochs_run=r['epochs_run'],initial_val_CE=r['initial_validation']['loss'],selected_val_CE=r['best_validation']['loss'],selected_weights_changed=r['selected_weights_changed'],optimizer_changed_weights=r['optimizer_changed_weights']))
 s.write(s.OUT/'training_summary.csv',training);print('ASSOCIATION QUERY DIAGNOSTICS COMPLETE')
if __name__=='__main__':main()

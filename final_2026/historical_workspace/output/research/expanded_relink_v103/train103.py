import common103 as c
import torch,numpy as np,pickle,json
from train95 import fit
from model95 import Relink,norm,tensors,loss

def main():
 p=c.verify();spec=p['training'];lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];assert not (c.OUT/'training_started.json').exists();c.save(c.OUT/'training_started.json',dict(data_sha256=lock['sha256'],plan_sha256=c.sha(c.OUT/'plan.json')));rows=pickle.load((c.OUT/'examples.pkl').open('rb'));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);summaries=[]
 # Test actual unknown candidate gradients, not padding alone.
 torch.manual_seed(1);m=Relink(*norm(rows));t=tensors(rows);t['pair'].requires_grad_(True);L,_=loss(m,t);L.backward();unknown=t['pad']&(t['labels']<0);assert unknown.any();assert torch.count_nonzero(t['pair'].grad[unknown])==0;assert torch.count_nonzero(t['pair'].grad[t['labels']>=0])>0
 for seed in spec['seeds']:
  folds=[];histories=[]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held];m,normal,init,states,h,grad=fit(tr,seed,spec['epochs'],va);folds.append((held,m,normal,init,states,grad));histories.append(h);c.write(c.OUT/'histories'/f's{seed}_{held}.csv',h)
  pooled=[sum(h[e]['validation_total'] for h in histories)/3 for e in range(spec['epochs'])];epoch=min(range(spec['epochs']),key=lambda e:(pooled[e],e))+1;selected=[]
  for held,m,normal,init,states,grad in folds:
   path=c.OUT/'models'/f's{seed}/oof/{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=states[epoch-1],norm=normal,seed=seed,epoch=epoch,held_scene=held,fit_scenes=[s for s in p['scenes'] if s!=held],data_sha256=lock['sha256']),path);selected.append(dict(held_scene=held,path=str(path),sha256=c.sha(path),gradient_max=grad))
  m,normal,init,states,hist,grad=fit(rows,seed,epoch);path=c.OUT/'models'/f's{seed}/full.pt';torch.save(dict(state_dict=states[-1],norm=normal,seed=seed,epoch=epoch,fit_scenes=p['scenes'],data_sha256=lock['sha256']),path);changes={n:float((states[-1][n]-init[n]).norm()) for n,v in m.named_parameters()};assert all(x>0 for x in changes.values());assert all(x>0 for x in grad.values());c.write(c.OUT/'histories'/f's{seed}_full.csv',hist);z=dict(seed=seed,epochs_budget=spec['epochs'],selected_epoch=epoch,parameters=sum(v.numel() for v in m.parameters()),full_optimizer_steps=epoch,OOF_optimizer_steps=3*spec['epochs'],full_checkpoint=str(path),full_sha256=c.sha(path),oof=selected,full_parameter_L2_changes=changes,full_gradient_max=grad,pooled_OOF_objective=pooled);summaries.append(z);print('TRAINED',seed,'epoch',epoch,'parameters',z['parameters'],flush=True)
 c.save(c.OUT/'training_summary.json',summaries);c.save(c.OUT/'model_lock.json',dict(before_tracking_calibration=True,unknown_pair_gradient_zero=True,full=[dict(seed=x['seed'],path=x['full_checkpoint'],sha256=x['full_sha256']) for x in summaries],OOF=[dict(seed=x['seed'],held_scene=r['held_scene'],path=r['path'],sha256=r['sha256']) for x in summaries for r in x['oof']]));c.verify()
if __name__=='__main__':main()

import common95 as c
import torch,numpy as np,pickle,json,hashlib
from model95 import Relink,norm,tensors,loss

def fit(rows,seed,epochs,validation=None):
 torch.manual_seed(seed);normalization=norm(rows);m=Relink(*normalization);initial={k:v.clone() for k,v in m.state_dict().items()};t=tensors(rows);vt=tensors(validation) if validation else None;opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001);states=[];history=[];grad=collections.Counter()
 for epoch in range(1,epochs+1):
  m.train();opt.zero_grad(set_to_none=True);L,stats=loss(m,t);assert torch.isfinite(L);L.backward()
  for name,p in m.named_parameters():assert p.grad is not None and torch.isfinite(p.grad).all();grad[name]=max(grad[name],float(p.grad.norm()))
  torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();states.append({k:v.detach().clone() for k,v in m.state_dict().items()})
  if vt is not None:
   m.eval()
   with torch.no_grad():_,val=loss(m,vt)
   stats.update(validation_total=val['total'],validation_query=val['query'],validation_pair=val['pair'])
  history.append(dict(epoch=epoch,**stats))
 return m,normalization,initial,states,history,dict(grad)
def main():
 p=c.verify();spec=json.loads((c.OUT/'train_plan.json').read_text());assert c.sha(c.OUT/'train_plan.json')==json.loads((c.OUT/'train_plan_lock.json').read_text())['sha256'];lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];rows=pickle.load(open(c.OUT/'examples.pkl','rb'));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);summaries=[]
 for seed in spec['seeds']:
  folds=[];histories=[]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held];m,normal,init,states,hist,grad=fit(tr,seed,spec['epochs'],va);folds.append((held,m,normal,init,states,grad));histories.append(hist);c.write(c.OUT/'histories'/f's{seed}_{held}.csv',hist)
  pooled=[sum(h[e]['validation_total'] for h in histories)/3 for e in range(spec['epochs'])];epoch=min(range(spec['epochs']),key=lambda e:(pooled[e],e))+1;selected=[]
  for held,m,normal,init,states,grad in folds:
   m.load_state_dict(states[epoch-1]);path=c.OUT/'models'/f's{seed}'/'oof'/f'{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=states[epoch-1],norm=normal,seed=seed,epoch=epoch,held_scene=held,fit_scenes=[s for s in p['scenes'] if s!=held],data_sha256=lock['sha256']),path);selected.append(dict(held_scene=held,path=str(path),sha256=c.sha(path),gradient_max=grad))
  m,normal,init,states,hist,grad=fit(rows,seed,epoch);path=c.OUT/'models'/f's{seed}'/'full.pt';torch.save(dict(state_dict=states[-1],norm=normal,seed=seed,epoch=epoch,fit_scenes=p['scenes'],data_sha256=lock['sha256']),path);changes={n:float((states[-1][n]-init[n]).norm()) for n,v in m.named_parameters()};assert sum(v for n,v in grad.items() if n.startswith('candidate.'))>0 and sum(v for n,v in grad.items() if n.startswith('no_match.'))>0;assert all(v>0 for v in changes.values());c.write(c.OUT/'histories'/f's{seed}_full.csv',hist);summary=dict(seed=seed,epochs_budget=spec['epochs'],selected_epoch=epoch,parameters=sum(v.numel() for v in m.parameters()),full_optimizer_steps=epoch,OOF_optimizer_steps=3*spec['epochs'],full_checkpoint=str(path),full_sha256=c.sha(path),oof=selected,full_parameter_L2_changes=changes,full_gradient_max=grad,pooled_OOF_objective=pooled,trained_on_training_prefixes_only=True);c.save(c.OUT/'models'/f's{seed}'/'summary.json',summary);summaries.append(summary);print('TRAINED',seed,'epoch',epoch,'parameters',summary['parameters'],flush=True)
 c.save(c.OUT/'training_summary.json',summaries);c.save(c.OUT/'model_lock.json',dict(before_any_closed_loop_calibration=True,full=[dict(seed=x['seed'],path=x['full_checkpoint'],sha256=x['full_sha256']) for x in summaries],OOF=[dict(seed=x['seed'],held_scene=r['held_scene'],path=r['path'],sha256=r['sha256']) for x in summaries for r in x['oof']]));c.verify()
import collections
if __name__=='__main__':main()

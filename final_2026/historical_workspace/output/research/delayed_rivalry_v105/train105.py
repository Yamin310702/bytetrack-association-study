import common105 as c
import torch,numpy as np,pickle,json,collections
from model105 import Relink,norm,pack,packrank,loss

def fit(rows,ranks,seed,epochs,validation=None,vranks=None):
 torch.manual_seed(seed);normal=norm(rows);m=Relink(normal);initial={k:v.clone() for k,v in m.state_dict().items()};tt=pack(rows);rt=packrank(ranks);vt=pack(validation) if validation else None;vrr=packrank(vranks or []);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001);states=[];hist=[];grad=collections.Counter()
 for epoch in range(1,epochs+1):
  m.train();opt.zero_grad(set_to_none=True);L,stats=loss(m,tt,rt);assert torch.isfinite(L);L.backward()
  for k,v in m.named_parameters():assert v.grad is not None and torch.isfinite(v.grad).all();grad[k]=max(grad[k],float(v.grad.norm()))
  torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();states.append({k:v.clone() for k,v in m.state_dict().items()})
  if vt is not None:
   m.eval()
   with torch.no_grad():_,vl=loss(m,vt,vrr)
   stats.update(validation_total=vl['total'],validation_rank=vl['rank'])
  hist.append(dict(epoch=epoch,**stats))
 return m,normal,initial,states,hist,dict(grad)

def main():
 p=c.verify();lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];assert not (c.OUT/'training_started.json').exists();c.save(c.OUT/'training_started.json',dict(data_sha256=lock['sha256'],plan_sha256=c.sha(c.OUT/'plan.json')));data=pickle.load((c.OUT/'examples.pkl').open('rb'));rows=data['rows'];ranks=data['ranks'];torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 torch.manual_seed(1);m=Relink(norm(rows));t=pack(rows);t['pair'].requires_grad_(True);L,_=loss(m,t);L.backward();unknown=t['pad']&(t['labels']<0);assert unknown.any() and torch.count_nonzero(t['pair'].grad[unknown])==0;assert torch.count_nonzero(t['pair'].grad[t['labels']>=0])>0;summaries=[]
 for seed in p['seeds']:
  folds=[];histories=[]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held];rk=[r for r in ranks if r['scene']!=held];rv=[r for r in ranks if r['scene']==held];m,normal,init,states,h,g=fit(tr,rk,seed,60,va,rv);folds.append((held,normal,states,g));histories.append(h);c.write(c.OUT/'histories'/f's{seed}_{held}.csv',h)
  obj=[float(np.mean([h[e]['validation_total'] for h in histories])) for e in range(60)];epoch=int(np.argmin(obj))+1;paths=[]
  for held,normal,states,g in folds:
   path=c.OUT/'models'/f's{seed}/oof/{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=states[epoch-1],norm=normal,epoch=epoch,seed=seed,fit_scenes=[s for s in p['scenes'] if s!=held]),path);paths.append(dict(held_scene=held,path=str(path),sha256=c.sha(path)))
  m,normal,init,states,h,g=fit(rows,ranks,seed,epoch);path=c.OUT/'models'/f's{seed}/full.pt';torch.save(dict(state_dict=states[-1],norm=normal,epoch=epoch,seed=seed,fit_scenes=p['scenes']),path);changes={k:float((v-init[k]).norm()) for k,v in m.state_dict().items() if k in dict(m.named_parameters())};assert all(v>0 for v in changes.values());assert all(v>0 for v in g.values());c.write(c.OUT/'histories'/f's{seed}_full.csv',h);summaries.append(dict(seed=seed,selected_epoch=epoch,parameters=sum(v.numel() for v in m.parameters()),OOF_objective=obj,gradient_max=g,parameter_changes=changes,full=dict(path=str(path),sha256=c.sha(path)),folds=paths));print('TRAINED',seed,'epoch',epoch,'params',summaries[-1]['parameters'],flush=True)
 c.save(c.OUT/'training_summary.json',summaries);c.save(c.OUT/'models_lock.json',dict(models=summaries,unknown_pair_gradient_zero=True,before_any_tracking_calibration=True));c.verify()
if __name__=='__main__':main()

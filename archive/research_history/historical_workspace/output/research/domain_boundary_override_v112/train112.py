import common112 as c
import torch,numpy as np,pickle,json,collections
from model110 import Verifier,norm,tensors,loss

def fit(rows,seed,epochs,validation=None):
 torch.manual_seed(seed);normal=norm(rows);m=Verifier(normal);initial={k:v.clone() for k,v in m.state_dict().items()};t=tensors(rows);vt=tensors(validation) if validation else None;opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001);states=[];hist=[];grad=collections.Counter()
 for e in range(1,epochs+1):
  m.train();opt.zero_grad(set_to_none=True);L,stats=loss(m,t);assert torch.isfinite(L);L.backward()
  for n,v in m.named_parameters():assert v.grad is not None and torch.isfinite(v.grad).all();grad[n]=max(grad[n],float(v.grad.norm()))
  torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();states.append({k:v.detach().clone() for k,v in m.state_dict().items()})
  if vt is not None:
   m.eval()
   with torch.no_grad():_,va=loss(m,vt)
   stats['validation_total']=va['total']
  hist.append(dict(epoch=e,**stats))
 return m,normal,initial,states,hist,dict(grad)

def main():
 p=c.verify();lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];assert not (c.OUT/'training_started.json').exists();c.save(c.OUT/'training_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),data_sha256=lock['sha256']));rows=pickle.load((c.OUT/'examples.pkl').open('rb'));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);summaries=[]
 for seed in p['seeds']:
  folds=[];hs=[]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held and r.get('temporal_age',0)==0];m,normal,initial,states,hist,grad=fit(tr,seed,60,va);folds.append((held,normal,states,grad));hs.append(hist);c.write(c.OUT/'histories'/f's{seed}_{held}.csv',hist)
  pooled=[sum(h[e]['validation_total'] for h in hs)/len(p['scenes']) for e in range(60)];epoch=min(range(60),key=lambda e:(pooled[e],e))+1;oof=[]
  for held,normal,states,grad in folds:
   path=c.OUT/'models'/f's{seed}/oof/{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=states[epoch-1],norm=normal,seed=seed,epoch=epoch,held_scene=held,fit_scenes=[s for s in p['scenes'] if s!=held],data_sha256=lock['sha256']),path);oof.append(dict(held_scene=held,path=str(path),sha256=c.sha(path),gradient_max=grad))
  m,normal,initial,states,hist,grad=fit(rows,seed,epoch);path=c.OUT/'models'/f's{seed}/full.pt';torch.save(dict(state_dict=states[-1],norm=normal,seed=seed,epoch=epoch,fit_scenes=p['scenes'],data_sha256=lock['sha256']),path);changes={n:float((states[-1][n]-initial[n]).norm()) for n,v in m.named_parameters()};assert all(v>0 for v in changes.values()) and all(v>0 for v in grad.values());t=tensors(rows);t['pair'].requires_grad_(True);m.zero_grad(set_to_none=True);L,_=loss(m,t);L.backward();unknown=t['allowed']&(t['labels']<0);assert unknown.any() and torch.count_nonzero(t['pair'].grad[unknown])==0;c.write(c.OUT/'histories'/f's{seed}_full.csv',hist);z=dict(seed=seed,base_seed=p['base_seed'],selected_epoch=epoch,budget=60,parameters=sum(v.numel() for v in m.parameters()),full_checkpoint=str(path),full_sha256=c.sha(path),oof=oof,pooled_OOF_objective=pooled,parameter_L2_changes=changes,gradient_max=grad,unknown_action_feature_gradient_zero=True);summaries.append(z);print('TRAINED',seed,'epoch',epoch,'params',z['parameters'],flush=True)
 c.save(c.OUT/'training_summary.json',summaries);c.save(c.OUT/'model_lock.json',dict(full=[dict(seed=r['seed'],path=r['full_checkpoint'],sha256=r['full_sha256']) for r in summaries],OOF=[dict(seed=r['seed'],held_scene=q['held_scene'],path=q['path'],sha256=q['sha256']) for r in summaries for q in r['oof']],before_closed_loop_calibration=True));c.verify()
if __name__=='__main__':main()

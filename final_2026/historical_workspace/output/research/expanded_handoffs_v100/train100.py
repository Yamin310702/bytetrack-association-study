import common100 as c
import json,pickle,torch,numpy as np,collections
from model99 import Residual,normalization,pack,packrank,loss

def fit(rows,ranks,seed,epochs,val=None,vr=None):
 torch.manual_seed(seed);norm=normalization(rows);m=Residual(norm);t=pack(rows);rt=packrank(ranks);vt=pack(val) if val else None;vrt=packrank(vr) if vr else None;opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);states=[];hist=[];grad=collections.Counter();hard=torch.tensor([i for i,r in enumerate(rows) if (r['labels']==0).any()],dtype=torch.long);gen=torch.Generator().manual_seed(seed);steps=0
 for e in range(1,epochs+1):
  m.train();total=0.;batches=0
  for ids in torch.randperm(len(rows),generator=gen).split(128):
   if len(hard):ids=torch.cat([ids,hard[torch.randint(len(hard),(8,),generator=gen)]])
   batch={k:v[ids] for k,v in t.items()};rr=None
   # One shared index vector preserves each positive/negative ranking tuple.
   if rt is not None:
    ri=torch.randint(len(ranks),(min(128,len(ranks)),),generator=gen);rr={k:v[ri] for k,v in rt.items()}
   opt.zero_grad(set_to_none=True);L,stats=loss(m,batch,rr);assert torch.isfinite(L);L.backward()
   for name,param in m.named_parameters():assert param.grad is not None and torch.isfinite(param.grad).all();grad[name]=max(grad[name],float(param.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;total+=float(L.detach());batches+=1
  m.eval()
  with torch.no_grad():_,vl=loss(m,vt,vrt) if vt is not None else loss(m,t,rt)
  
  if e%5==0:print('TRAIN EPOCH',seed,e,'fit_rows',len(rows),'loss',round(vl['total'],5),flush=True)
  hist.append(dict(epoch=e,train_loss=total/batches,**{'validation_'+k:v for k,v in vl.items()}));states.append({k:v.clone() for k,v in m.state_dict().items()})
 return m,norm,states,hist,dict(grad),steps

def main():
 p=c.verify();collection=json.loads((c.OUT/'collection.json').read_text());assert c.sha(c.OUT/'examples.pkl')==collection['examples_sha256'];data=pickle.load((c.OUT/'examples.pkl').open('rb'));rows=data['rows'];ranks=data['ranks'];assert not (c.OUT/'train_plan.json').exists();c.save(c.OUT/'train_plan.json',dict(data_sha256=collection['examples_sha256'],epochs=20,batch=128,extra_knownnegative_rows_per_batch=8,seeds=p['seeds'],lr=.001,wd=.0001,bound=2,rankmargin=.25,folds=p['scenes'],epoch_selection='minimum pooled OOF held-scene loss, no external metrics',sources={f:c.sha(c.H/f) for f in ['model99.py','train100.py']}));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);summaries=[]
 # Explicit unknown feature gradient test: masks exclude unknown candidates from supervision.
 norm=normalization(rows);test=Residual(norm);test.pair[-1].weight.data.fill_(.05);test.query[-1].weight.data.fill_(.05);tt=pack(rows[:64]);tt['p'].requires_grad_(True);L,_=loss(test,tt);L.backward();assert torch.count_nonzero(tt['p'].grad[tt['y']<0])==0;assert torch.count_nonzero(tt['p'].grad[tt['y']>=0])>0
 for seed in p['seeds']:
  folds=[];histories=[]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held];rk=[r for r in ranks if r['scene']!=held];rv=[r for r in ranks if r['scene']==held];m,norm,states,h,grad,steps=fit(tr,rk,seed,20,va,rv);folds.append((held,norm,states,grad,steps));histories.append(h);c.write(c.OUT/'history'/f'{seed}_{held}.csv',h);print('OOF TRAIN',seed,held,flush=True)
  objective=[np.mean([h[e]['validation_total'] for h in histories]) for e in range(20)];epoch=int(np.argmin(objective))+1;paths=[]
  for held,norm,states,grad,steps in folds:
   path=c.OUT/'models'/f's{seed}'/'oof'/f'{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=states[epoch-1],norm=norm,seed=seed,epoch=epoch,fit_scenes=[s for s in p['scenes'] if s!=held]),path);paths.append(dict(path=str(path),sha256=c.sha(path),held=held))
  m,norm,states,h,grad,steps=fit(rows,ranks,seed,epoch);path=c.OUT/'models'/f's{seed}'/'full.pt';torch.save(dict(state_dict=states[-1],norm=norm,seed=seed,epoch=epoch,fit_scenes=p['scenes']),path);assert max(v for k,v in grad.items() if k.startswith('pair'))>0 and max(v for k,v in grad.items() if k.startswith('query'))>0;c.write(c.OUT/'history'/f'{seed}_full.csv',h);summary=dict(seed=seed,selected_epoch=epoch,OOF_epochs_budget=20,parameters=sum(v.numel() for v in m.parameters()),full_steps=steps,gradient_max=grad,full=dict(path=str(path),sha256=c.sha(path)),folds=paths,OOF_objective=objective);summaries.append(summary);print('FULL TRAIN',seed,'epoch',epoch,flush=True)
 c.save(c.OUT/'models_lock.json',dict(before_closed_loop=True,models=summaries,unknown_feature_gradient_zero=True,training_data_sha256=c.sha(c.OUT/'examples.pkl')));c.verify()
if __name__=='__main__':main()

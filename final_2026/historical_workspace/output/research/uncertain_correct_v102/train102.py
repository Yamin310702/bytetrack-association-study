import common102 as c
import json,pickle,torch,numpy as np,collections
from model102 import Judge,normalization,pack,loss

def fit(rows,seed,epochs,val=None):
 torch.manual_seed(seed);norm=normalization(rows);m=Judge(norm);t=pack(rows);vt=pack(val) if val else t;opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);states=[];hist=[];grad=collections.Counter();hard=torch.tensor([i for i,r in enumerate(rows) if ((r['labels']==1)|(r['labels']==2)).any()],dtype=torch.long);gen=torch.Generator().manual_seed(seed);steps=0
 for e in range(epochs):
  m.train();tot=0.;nb=0
  for ix in torch.randperm(len(rows),generator=gen).split(128):
   if len(hard):ix=torch.cat([ix,hard[torch.randint(len(hard),(16,),generator=gen)]])
   tt={k:v[ix] for k,v in t.items()};opt.zero_grad(set_to_none=True);L,_=loss(m,tt);assert torch.isfinite(L);L.backward()
   for k,v in m.named_parameters():assert v.grad is not None and torch.isfinite(v.grad).all();grad[k]=max(grad[k],float(v.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;tot+=float(L.detach());nb+=1
  m.eval()
  with torch.no_grad():_,vl=loss(m,vt)
  hist.append(dict(epoch=e+1,train_loss=tot/nb,**{'validation_'+k:v for k,v in vl.items()}));states.append({k:v.clone() for k,v in m.state_dict().items()})
 return m,norm,states,hist,dict(grad),steps

def main():
 p=c.verify();info=json.loads((c.OUT/'collection.json').read_text());assert c.sha(c.OUT/'examples.pkl')==info['examples_sha256'];rows=pickle.load((c.OUT/'examples.pkl').open('rb'))['rows'];assert not (c.OUT/'train_started.json').exists();c.save(c.OUT/'train_started.json',dict(examples_sha256=info['examples_sha256'],protocol_sha256=c.sha(c.OUT/'plan.json')));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 # Unknown pair features must have no supervised gradient.
 torch.manual_seed(1);test=Judge(normalization(rows));t=pack(rows[:128]);t['p'].requires_grad_(True);L,_=loss(test,t);L.backward();assert torch.count_nonzero(t['p'].grad[t['y']<0])==0;assert torch.count_nonzero(t['p'].grad[t['y']>=0])>0
 summaries=[]
 for seed in p['seeds']:
  folds=[]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held];m,norm,states,h,grad,steps=fit(tr,seed,20,va);folds.append(dict(held=held,norm=norm,states=states,history=h,grad=grad,steps=steps));c.write(c.OUT/'history'/f'{seed}_{held}.csv',h);print('OOF TRAINED',seed,held,flush=True)
  obj=[float(np.mean([f['history'][e]['validation_total'] for f in folds])) for e in range(20)];epoch=int(np.argmin(obj))+1;paths=[];neg=[];diagnostic=[]
  for f in folds:
   held=f['held'];m=Judge(f['norm']);m.load_state_dict(f['states'][epoch-1]);m.eval();va=[r for r in rows if r['scene']==held];vt=pack(va)
   with torch.no_grad():probs=m.evidence(vt['p'],vt['q']).sigmoid().numpy()
   for i,r in enumerate(va):
    for j,y in enumerate(r['labels']):
     if y>=0:
      diagnostic.append(dict(scene=held,frame=r['frame'],source=r['source'],det=r['det_indices'][j],label=int(y),free=bool(r['free'][j]),p_same=float(probs[i,j])))
      if y==2 and r['free'][j]:neg.append(float(probs[i,j]))
   path=c.OUT/'models'/f's{seed}/oof/{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=m.state_dict(),norm=f['norm'],seed=seed,epoch=epoch,fit_scenes=[s for s in p['scenes'] if s!=held]),path);paths.append(dict(path=str(path),sha256=c.sha(path),held=held))
  # With no known free negative evidence, cannot certify a permissive cutoff.
  cutoff=max(.995,max(neg)+1e-6) if neg else 1.;cutoff=min(cutoff,1.);c.write(c.OUT/'OOF_scores'/f's{seed}.csv',diagnostic)
  m,norm,states,h,grad,steps=fit(rows,seed,epoch);path=c.OUT/'models'/f's{seed}/full.pt';torch.save(dict(state_dict=states[-1],norm=norm,seed=seed,epoch=epoch,fit_scenes=p['scenes']),path);c.write(c.OUT/'history'/f'{seed}_full.csv',h);summary=dict(seed=seed,selected_epoch=epoch,parameters=sum(v.numel() for v in m.parameters()),gradient_max=grad,full_steps=steps,cutoff=cutoff,calibration_known_free_negatives=len(neg),calibration_max_wrong=max(neg) if neg else None,OOF_objective=obj,full=dict(path=str(path),sha256=c.sha(path)),folds=paths,OOF_known_free_acceptances={str(k):sum(z['label']==k and z['free'] and z['p_same']>=cutoff for z in diagnostic) for k in range(3)});summaries.append(summary);print('FULL',seed,'epoch',epoch,'cutoff',cutoff,'accepted',summary['OOF_known_free_acceptances'],flush=True)
 c.save(c.OUT/'models_lock.json',dict(models=summaries,unknown_feature_gradient_zero=True,examples_sha256=info['examples_sha256'],before_closed_loop=True));c.verify()
if __name__=='__main__':main()

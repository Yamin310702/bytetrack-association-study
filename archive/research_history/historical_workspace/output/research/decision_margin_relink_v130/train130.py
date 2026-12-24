"""Only loss differs between the two continuation arms; true backpropagation."""
import common130 as c
import torch,numpy as np,pickle,json,copy,time
from model129 import load
from model95 import load as loadbase
from train129 import batch,objective
from train127 import teacher_actions
def decision_loss(m,t,bias):
 risk=m(t['context'],t['source']);base=t['scores']-t['no'][:,None]-bias;adv=base-4*risk.sigmoid();known=t['allowed']&(t['labels']>=0);unsafe=known&(t['labels']==0);active=unsafe&(adv.detach()>-.25);safe=known&(t['labels']==1)&(base>0);zero=risk.sum()*0
 if active.any():
  h=torch.relu(adv[active]+.25);w=1+2*t['hard'][active].float();negative=(h*w).sum()/w.sum()
 else:negative=zero
 positive=torch.relu(torch.minimum(torch.full_like(base[safe],.25),.5*base[safe])-adv[safe]).mean() if safe.any() else zero
 return .5*(negative+positive),dict(negative_hinge=float(negative.detach()),positive_hinge=float(positive.detach()),active_unsafe=int(active.sum()),known_unsafe=int(unsafe.sum()),protected_base_positive=int(safe.sum()))
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 c.save(c.OUT/'training_started.json',dict(actual_backprop=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(c.prior.OUT/'examples.pkl','rb'));aux=pickle.load(open(c.prior.OUT/'source_aux.pkl','rb'));temporal=pickle.load(open(c.prior.OUT/'temporal_rivals.pkl','rb'))
 for i,r in enumerate(rows):r['row_index']=i
 history=[];checks=[];saved={};clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==held));teacher,_=loadbase(next(x['path'] for x in p['original_V95_models'] if x['seed']==seed and x['scene']==held));warm,meta=load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==held));actions=teacher_actions(teacher,p['biases'][str(seed)],p)
   fit=[r for r in rows if r['scene']!=held and r['view']=='extended'];val=[r for r in rows if r['scene']==held and r['frame']<=p['train_end'][held] and r['view']=='extended'];af=[r for r in aux if r['scene']!=held];av=[r for r in aux if r['scene']==held and r['frame']<=p['train_end'][held]];tf=[r for r in temporal if r['scene']!=held];tv=[r for r in temporal if r['scene']==held];assert held not in {r['scene'] for r in fit+af}
   aa=batch(fit,base,teacher,actions,p['biases'][str(seed)]);bb=batch(val,base,teacher,actions,p['biases'][str(seed)]);ax=(torch.tensor(np.array([r['source'] for r in af],np.float32)),torch.tensor([r['label'] for r in af]));bx=(torch.tensor(np.array([r['source'] for r in av],np.float32).reshape(-1,18)),torch.tensor([r['label'] for r in av]));warmstate={k:v.clone() for k,v in warm.state_dict().items()};basestate={k:v.clone() for k,v in base.state_dict().items()}
   for mode in p['modes']:
    torch.manual_seed(seed);m=copy.deepcopy(warm).requires_grad_(True);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);fold=[];grad=[]
    with torch.no_grad():a=warm(aa['context'],aa['source']);b=m(aa['context'],aa['source']);assert torch.equal(a,b)
    for ep in range(1,61):
     m.train();opt.zero_grad(set_to_none=True);old,parts=objective(m,aa,ax,tf,p['biases'][str(seed)],True);dl,dp=decision_loss(m,aa,p['biases'][str(seed)]);loss=old+(dl if mode=='decision_margin' else 0);assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));assert np.isfinite(gn);grad.append(gn);opt.step();m.eval()
     with torch.no_grad():vo,_=objective(m,bb,bx,tv,p['biases'][str(seed)],False);vd,_=decision_loss(m,bb,p['biases'][str(seed)]);vl=vo+vd
     assert torch.isfinite(vl);history.append(dict(mode=mode,seed=seed,held_scene=held,epoch=ep,total_updates=30+ep,train_loss=float(loss.detach()),old_train_loss=float(old.detach()),decision_train_loss=float(dl.detach()),validation_loss=float(vl),gradient_norm=gn,**dp));fold.append({k:v.detach().clone() for k,v in m.state_dict().items()})
    assert max(grad)>0 and any(not torch.equal(m.state_dict()[k],v) for k,v in warmstate.items() if k not in ['cm','cs','sm','ss']);assert all(torch.equal(m.state_dict()[k],warmstate[k]) for k in ['cm','cs','sm','ss']);assert all(torch.equal(base.state_dict()[k],v) for k,v in basestate.items());saved[mode,seed,held]=(meta,fold);checks.append(dict(mode=mode,seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),entire_held_video_excluded=True,warmstart_outputs_exact=True,normalizers_frozen=True,base_unchanged=True,parameters=2226,additional_updates=60,gradients_nonzero=True));c.write(c.OUT/'training_history.csv',history);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',mode,seed,held,'val',round(float(vl),4),flush=True)
 choices={}
 for mode in p['modes']:
  choices[mode]={}
  for seed in p['seeds']:
   vals=[float(np.mean([r['validation_loss'] for r in history if r['mode']==mode and r['seed']==seed and r['epoch']==ep])) for ep in range(1,61)];ep=int(np.argmin(vals))+1;choices[mode][str(seed)]=dict(additional_epoch=ep,total_updates=30+ep,validation_loss=vals[ep-1],values=vals)
   for held in p['scenes']:
    meta,fold=saved[mode,seed,held];path=c.OUT/'models'/mode/f's{seed}'/f'{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(norm=meta['norm'],state_dict=fold[ep-1],seed=seed,epoch=ep,total_updates=30+ep,held_scene=held,mode=mode,fit_scenes=[x['scene'] for x in p['inputs'] if x['scene']!=held],source_checkpoint_sha256=next(x['sha256'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==held)),path)
 c.save(c.OUT/'checkpoint_choice.json',choices);c.save(c.OUT/'training_complete.json',dict(checks=checks,actual_backprop=True,models=18,seconds=time.perf_counter()-clock,selection_before_native_metrics=True))
if __name__=='__main__':main()

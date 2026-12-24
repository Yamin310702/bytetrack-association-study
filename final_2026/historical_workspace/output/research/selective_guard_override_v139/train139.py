import common139 as c
import torch,numpy as np,pickle,json,time,collections
from model139 import Override
from model137 import load as loadfrozen
def loss_group(z,y,hard,case,mask):
 parts=[]
 for v in [0,1]:
  ids=torch.nonzero(mask&(y==v)).flatten()
  if not len(ids):continue
  cc=collections.Counter(case[i] for i in ids.tolist());w=torch.tensor([(3. if bool(hard[i]) else 1.)/cc[case[i]] for i in ids.tolist()]);a=torch.nn.functional.binary_cross_entropy_with_logits(z[ids],y[ids].float(),reduction='none');parts.append((w*a).sum()/w.sum())
 return torch.stack(parts).mean() if parts else z.sum()*0
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();lock=json.loads((c.OUT/'data_lock.json').read_text())
 for f in lock['files']:assert c.sha(f['path'])==f['sha256']
 c.save(c.OUT/'training_started.json',dict(backprop=True,final_update200_fixed=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);hist=[];checks=[];clock=time.perf_counter()
 for f in lock['files']:
  seed=f['seed'];held=f['held_scene'];rows=pickle.load(open(f['path'],'rb'));assert held not in {r['scene'] for r in rows};x=np.array([r['features'] for r in rows],np.float32);frozen,_=loadfrozen(next(r['path'] for r in p['trained_models'] if r['seed']==seed and r['scene']==held));mean=np.r_[frozen.cm.numpy(),x[:,64:].mean(0)];std=np.r_[frozen.cs.numpy(),np.maximum(x[:,64:].std(0),.05)];norm=(mean,std);torch.manual_seed(seed);m=Override(norm);assert sum(v.numel() for v in m.parameters())==1185;init={k:v.clone() for k,v in m.state_dict().items()};X=torch.tensor(x);y=torch.tensor([r['label'] for r in rows]);hard=torch.tensor([r['hard_negative'] for r in rows]);case=[r['case'] for r in rows];known=y>=0;blocked=torch.tensor([r['A0']<=0 for r in rows])&known;groups=collections.defaultdict(list)
  for i,r in enumerate(rows):groups[r['case']].append(i)
  ranking=[(torch.tensor([i for i in ids if y[i]==1]),torch.tensor([i for i in ids if y[i]==0])) for ids in groups.values() if any(y[i]==1 for i in ids) and any(y[i]==0 for i in ids)];conditional=bool((y[blocked]==1).any() and (y[blocked]==0).any());maxgn=0.
  with torch.no_grad():assert bool((m(X).sigmoid()==.5).all())
  if f['training_supported']:
   opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
   for ep in range(1,201):
    opt.zero_grad(set_to_none=True);z=m(X);bce=loss_group(z,y,hard,case,known);bc=loss_group(z,y,hard,case,blocked) if conditional else z.sum()*0;rank=torch.stack([torch.relu(.25+z[neg]-z[pos].max()).mean() for pos,neg in ranking]).mean() if ranking else z.sum()*0;loss=bce+.5*bc+.5*rank;assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));assert np.isfinite(gn);maxgn=max(maxgn,gn);opt.step();hist.append(dict(seed=seed,held_scene=held,update=ep,loss=float(loss.detach()),known_BCE=float(bce.detach()),blocked_BCE=float(bc.detach()),ranking=float(rank.detach()),gradient_norm=gn))
   assert maxgn>0 and any(not torch.equal(m.state_dict()[k],v) for k,v in init.items() if k not in ['mean','std'])
  assert torch.equal(m.mean,init['mean']) and torch.equal(m.std,init['std'])
  with torch.no_grad():prob=m(X).sigmoid().numpy()
  scope=np.array([r['actual_scope'] for r in rows]);path=c.OUT/'models'/f's{seed}'/f'{held}.pt';path.parent.mkdir(exist_ok=True,parents=True);torch.save(dict(norm=norm,state_dict=m.state_dict(),seed=seed,held_scene=held,fit_scenes=f['fit_scenes'],trained=f['training_supported'],updates=200 if f['training_supported'] else 0,threshold=.90,training_data_sha256=f['sha256']),path);check=dict(seed=seed,held_scene=held,fit_scenes=f['fit_scenes'],whole_held_video_excluded=True,trained=f['training_supported'],updates=200 if f['training_supported'] else 0,parameters=1185,conditional_blocked_loss_available=conditional,fit_actual_scope_edges=int(scope.sum()),fit_actual_scope_safe=sum(r['label']==1 and r['actual_scope'] for r in rows),fit_actual_scope_unsafe=sum(r['label']==0 and r['actual_scope'] for r in rows),fit_actual_scope_unknown=sum(r['label']==-1 and r['actual_scope'] for r in rows),fit_permissions=int(((prob>=.90)&scope).sum()),fit_safe_permissions=sum(prob[i]>=.90 and r['actual_scope'] and r['label']==1 for i,r in enumerate(rows)),fit_unsafe_permissions=sum(prob[i]>=.90 and r['actual_scope'] and r['label']==0 for i,r in enumerate(rows)),maximum_gradient_norm=maxgn,model=str(path),sha256=c.sha(path));checks.append(check);c.write(c.OUT/'training_history.csv',hist);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',seed,held,'scope safe/unsafe/unknown',check['fit_actual_scope_safe'],check['fit_actual_scope_unsafe'],check['fit_actual_scope_unknown'],'permissions',check['fit_permissions'],flush=True)
 c.save(c.OUT/'training_complete.json',dict(checks=checks,models=len(checks),models_actually_trained=sum(r['trained'] for r in checks),backprop=True,seconds=time.perf_counter()-clock,fixed_final200=True,no_held_loss_or_metric_selection=True))
if __name__=='__main__':main()


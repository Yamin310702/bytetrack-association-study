import common108 as c
import torch,numpy as np,pickle,json,collections
from model108 import Protected,norm,tensors,loss,load_teacher

def fit(rows,seed,epochs,ref,validation=None):
 torch.manual_seed(seed);normal=norm(rows);teacher,_=load_teacher(ref['path']);m=Protected(normal,teacher,ref['bias']);initial={k:v.detach().clone() for k,v in m.state_dict().items()};t=tensors(rows);vt=tensors(validation) if validation else None;opt=torch.optim.AdamW(m.residual.parameters(),lr=.001,weight_decay=.0001);states=[];hist=[];grad=collections.Counter()
 for e in range(1,epochs+1):
  m.train();m.teacher.eval();opt.zero_grad(set_to_none=True);L,stats=loss(m,t);assert torch.isfinite(L);L.backward()
  for n,v in m.residual.named_parameters():assert v.grad is not None and torch.isfinite(v.grad).all();grad[n]=max(grad[n],float(v.grad.norm()))
  assert all(v.grad is None for v in m.teacher.parameters());torch.nn.utils.clip_grad_norm_(m.residual.parameters(),5);opt.step();states.append({k:v.detach().clone() for k,v in m.state_dict().items()})
  if vt is not None:
   m.eval()
   with torch.no_grad():_,v=loss(m,vt)
   stats.update(validation_total=v['total'],validation_protection=v['protection'])
  hist.append(dict(epoch=e,**stats))
 assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items() if k.startswith('teacher.'))
 return m,normal,initial,states,hist,dict(grad)

def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];c.save(c.OUT/'training_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),data_sha256=lock['sha256']));rows=pickle.load((c.OUT/'examples.pkl').open('rb'));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);refs={r['seed']:r for r in p['teacher_models']};summaries=[]
 for seed in p['seeds']:
  folds=[];histories=[];ref=refs[seed]
  for held in p['scenes']:
   tr=[r for r in rows if r['scene']!=held];va=[r for r in rows if r['scene']==held];m,normal,initial,states,hist,grad=fit(tr,seed,60,ref,va);folds.append((held,normal,states,grad));histories.append(hist);c.write(c.OUT/'histories'/f's{seed}_{held}.csv',hist)
  pooled=[sum(h[e]['validation_total'] for h in histories)/3 for e in range(60)];epoch=min(range(60),key=lambda e:(pooled[e],e))+1;selected=[]
  def ckpt(normal,state,held,fit_scenes):return dict(state_dict=state,norm=normal,seed=seed,epoch=epoch,held_scene=held,fit_scenes=fit_scenes,teacher_path=ref['path'],teacher_sha256=ref['sha256'],teacher_bias=ref['bias'],data_sha256=lock['sha256'])
  for held,normal,states,grad in folds:
   path=c.OUT/'models'/f's{seed}/oof/{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(ckpt(normal,states[epoch-1],held,[s for s in p['scenes'] if s!=held]),path);selected.append(dict(held_scene=held,path=str(path),sha256=c.sha(path),gradient_max=grad))
  m,normal,initial,states,hist,grad=fit(rows,seed,epoch,ref);path=c.OUT/'models'/f's{seed}/full.pt';torch.save(ckpt(normal,states[-1],None,p['scenes']),path);changes={n:float((states[-1]['residual.'+n]-initial['residual.'+n]).norm()) for n,v in m.residual.named_parameters()};assert all(v>0 for v in changes.values()) and all(v>0 for v in grad.values());c.write(c.OUT/'histories'/f's{seed}_full.csv',hist)
  # True masked unknown feature-gradient test at TRAINED weights, including frozen teacher feature path.
  t=tensors(rows);t['pair'].requires_grad_(True);m.zero_grad(set_to_none=True);L,_=loss(m,t);L.backward();unknown=t['pad']&(t['labels']<0);assert unknown.any() and torch.count_nonzero(t['pair'].grad[unknown])==0
  with torch.no_grad():s,n,bs,bn,dp,dn=m.components(t['pair'],t['query']);assert dp.abs().max()<=.5 and dn.abs().max()<=.5
  z=dict(seed=seed,selected_epoch=epoch,epochs_budget=60,trainable_parameters=sum(v.numel() for v in m.residual.parameters()),frozen_teacher_parameters=sum(v.numel() for v in m.teacher.parameters()),full_checkpoint=str(path),full_sha256=c.sha(path),oof=selected,pooled_OOF_objective=pooled,full_parameter_L2_changes=changes,full_gradient_max=grad,unknown_feature_gradient_zero=True,teacher_parameters_unchanged=True);summaries.append(z);print('TRAINED',seed,'epoch',epoch,flush=True)
 c.save(c.OUT/'training_summary.json',summaries);c.save(c.OUT/'model_lock.json',dict(before_tracking_calibration=True,full=[dict(seed=r['seed'],path=r['full_checkpoint'],sha256=r['full_sha256']) for r in summaries],OOF=[dict(seed=r['seed'],held_scene=q['held_scene'],path=q['path'],sha256=q['sha256']) for r in summaries for q in r['oof']]));c.verify()
if __name__=='__main__':main()

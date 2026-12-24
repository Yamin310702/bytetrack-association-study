"""Fine-tune only V95's two small MLP heads by backpropagation."""
import common127 as c
import numpy as np,torch,pickle,collections,json,copy,time
from model95 import load,tensors
from decoder96 import Decoder
def augmented(rows,teacher,bias,actions):
 t=tensors(rows);n,k=t['allowed'].shape;long=torch.zeros((n,k),dtype=torch.bool);prot=torch.zeros_like(long);safe_no=torch.zeros(n,dtype=torch.bool)
 with torch.no_grad():ss,nn=teacher(t['pair'],t['query']);adv=ss-nn[:,None]-bias
 for i,r in enumerate(rows):
  z=len(r['labels']);long[i,:z]=torch.tensor(r['long_mask']);old=actions.get((r['scene'],r['frame'],r['new_ID']))
  if old is not None:
   for j,tid in enumerate(r['candidate_IDs']):
    if tid==old and r['allowed'][j] and r['labels'][j]==1:prot[i,j]=True
  valid=t['allowed'][i]
  safe_no[i]=r['complete'] and not r['positive'] and bool(valid.any()) and bool((adv[i,valid]<=0).all())
 t.update(long=long,protect=prot,safe_no=safe_no,teacher_adv=adv.detach());return t
def objective(m,t,bias,protection=True):
 scores,no=m(t['pair'],t['query']);known=t['allowed']&(t['labels']>=0);pos=known&(t['labels']==1);adv=scores-no[:,None]-bias;zero=scores.sum()*0
 logits=torch.cat([(scores-bias).masked_fill(~known,-1e4),no[:,None]],1);lp=logits.log_softmax(1);ce=torch.where(t['positive'],-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1),-lp[:,-1]);groups=[]
 for isp in [True,False]:
  mask=t['supervised']&(t['positive']==isp)
  if mask.any():groups.append(ce[mask].mean())
 q=torch.stack(groups).mean() if groups else zero;parts=[]
 for mask,target in [(t['pad']&(t['labels']==1),1),(t['allowed']&(t['labels']==0),0),(t['pad']&~t['allowed']&(t['labels']==0),0)]:
  if mask.any():
   z=torch.nn.functional.binary_cross_entropy_with_logits(scores[mask],torch.full_like(scores[mask],float(target)),reduction='none');w=1+t['hard'][mask].float();parts.append((z*w).sum()/w.sum())
 pair=torch.stack(parts).mean() if parts else zero;parts=[]
 for y in [1,0]:
  mask=t['long']&known&(t['labels']==y)
  if mask.any():parts.append(torch.nn.functional.binary_cross_entropy_with_logits(adv[mask],torch.full_like(adv[mask],float(y))))
 long=torch.stack(parts).mean() if parts else zero;hinges=[];anchor_mask=torch.zeros_like(known)
 if protection:
  for i in range(len(scores)):
   pp=t['protect'][i]
   if pp.any():
    good=adv[i,pp].max();rivals=adv[i,known[i]&(t['labels'][i]==0)];hinges.append(torch.relu(.25-good));
    if len(rivals):hinges.append(torch.relu(.25+rivals-good).mean())
    anchor_mask[i]=known[i]
   elif t['safe_no'][i]:hinges.append(torch.relu(.25+adv[i,known[i]]).mean());anchor_mask[i]=known[i]
 preserve=torch.stack(hinges).mean() if hinges else zero;anchor=(adv[anchor_mask]-t['teacher_adv'][anchor_mask]).square().mean() if anchor_mask.any() else zero
 return q+.25*pair,long,preserve,anchor
def total(m,a,b,bias,protection=True):
 x=objective(m,a,bias,protection);y=objective(m,b,bias,protection)
 val=.5*x[0]+.5*y[0]+.5*y[1]
 if protection:val=val+.25*(x[2]+y[2])+.025*(x[3]+y[3])
 return val
def teacher_actions(teacher,bias,p):
 out={}
 for inp in p['inputs']:
  seq=inp['scene'];dec=Decoder({0:teacher},{0:bias})
  for r in c.records(seq):dec.apply(r['frame'],r['outputs'],r['stock'])
  for a in dec.actions:out[seq,a['frame'],a['new_ID']]=a['old_ID']
 return out
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(lock['path'])==lock['sha256'];c.save(c.OUT/'training_started.json',dict(actual_backprop=True,protected_scenes_excluded=p['excluded']))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(lock['path'],'rb'));logs=[];checks=[];states={};clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   torch.manual_seed(seed);ref=next(r for r in p['models'] if r['seed']==seed and r['scene']==held);teacher,meta=load(ref['path']);m=copy.deepcopy(teacher).requires_grad_(True);bias=p['biases'][str(seed)];actions=teacher_actions(teacher,bias,p)
   fit=[r for r in rows if r['scene']!=held];val=[r for r in rows if r['scene']==held and r['frame']<=p['train_end'][held]];assert held not in {r['scene'] for r in fit}
   aa=[augmented([r for r in fit if r['view']==v],teacher,bias,actions) for v in ['stock','extended']];bb=[augmented([r for r in val if r['view']==v],teacher,bias,actions) for v in ['stock','extended']]
   original={k:v.clone() for k,v in teacher.state_dict().items()};assert all(torch.equal(v,original[k]) for k,v in m.state_dict().items());assert sum(x.numel() for x in m.parameters())==562
   with torch.no_grad():
    a,b=m(aa[0]['pair'],aa[0]['query']);x,y=teacher(aa[0]['pair'],aa[0]['query']);assert torch.equal(a,x) and torch.equal(b,y)
   opt=torch.optim.AdamW(m.parameters(),lr=p['optimizer']['lr'],weight_decay=p['optimizer']['weight_decay']);gradchecks=[];foldstates=[]
   for epoch in range(1,31):
    m.train();opt.zero_grad(set_to_none=True);loss=total(m,*aa,bias);assert torch.isfinite(loss);loss.backward();norms={name:float(sum(v.grad.square().sum() for v in head.parameters()).sqrt()) for name,head in [('candidate',m.candidate),('no_match',m.no_match)]};assert all(np.isfinite(x) for x in norms.values());torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();gradchecks.append(norms);m.eval()
    with torch.no_grad():vl=float(total(m,*bb,bias,protection=False))
    st={k:v.detach().clone() for k,v in m.state_dict().items()};foldstates.append(st);logs.append(dict(seed=seed,held_scene=held,epoch=epoch,training_loss=float(loss.detach()),validation_loss=vl,**{k+'_grad':v for k,v in norms.items()}))
   for k in ['pm','ps','qm','qs']:assert torch.equal(m.state_dict()[k],original[k])
   assert all(torch.equal(v,original[k]) for k,v in teacher.state_dict().items());changed=max(float((m.state_dict()[k]-v).abs().max()) for k,v in original.items());assert changed>0 and all(any(g[k]>0 for g in gradchecks) for k in ['candidate','no_match'])
   states[seed,held]=(meta,foldstates);checks.append(dict(seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),fit_query_views=len(fit),entire_held_video_excluded=True,parameters=562,head_gradients_nonzero=True,normalization_frozen=True,teacher_unchanged=True,init_predictions_exact=True,max_weight_change=changed,protected_positive_pairs=sum(int(t['protect'].sum()) for t in aa),protected_no_match_views=sum(int(t['safe_no'].sum()) for t in aa)))
   c.write(c.OUT/'training_history.csv',logs);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',seed,held,'loss',round(logs[-1]['training_loss'],4),'val',round(vl,4),flush=True)
 selections={}
 for seed in p['seeds']:
  values=[float(np.mean([r['validation_loss'] for r in logs if r['seed']==seed and r['epoch']==ep])) for ep in range(1,31)];best=int(np.argmin(values))+1;selections[str(seed)]=dict(best_epoch=best,mean_validation_loss=values[best-1],per_epoch=values)
  for held in p['scenes']:
   meta,ss=states[seed,held]
   for rule,epoch in [('e010',10),('e020',20),('e030',30),('best_loss',best)]:
    path=c.OUT/'models'/f's{seed}'/held/f'{rule}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=ss[epoch-1],norm=meta['norm'],seed=seed,epoch=epoch,held_scene=held,fit_scenes=[r['scene'] for r in p['inputs'] if r['scene']!=held],data_sha256=lock['sha256']),path)
 c.save(c.OUT/'checkpoint_rules.json',selections);c.save(c.OUT/'training_complete.json',dict(checks=checks,epochs=30,folds=3,seeds=3,actual_backprop=True,seconds=time.perf_counter()-clock,selected_before_native_metrics=True))
if __name__=='__main__':main()

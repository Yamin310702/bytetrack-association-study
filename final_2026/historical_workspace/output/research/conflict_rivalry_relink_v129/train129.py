"""Backpropagate source-conflict, candidate safety and rivalry preservation losses."""
import common129 as c
import torch,numpy as np,pickle,json,time
from model129 import Safety
from model95 import load as loadbase,tensors
from train127 import teacher_actions
def batch(rows,base,v95,actions,bias):
 t=tensors(rows);n,k=t['allowed'].shape;context=np.zeros((n,k,64),np.float32);source=np.zeros((n,k,18),np.float32);protect=np.zeros((n,k),bool)
 for i,r in enumerate(rows):
  z=len(r['pair']);context[i,:z]=r['context'];source[i,:z]=r['source'];old=actions.get((r['scene'],r['frame'],r['new_ID']))
  if old is not None:
   for j,tid in enumerate(r['candidate_IDs']):protect[i,j]=tid==old and r['allowed'][j] and r['labels'][j]==1
 with torch.no_grad():scores,no=base(t['pair'],t['query'])
 t.update(context=torch.tensor(context),source=torch.tensor(source),protect=torch.tensor(protect),scores=scores,no=no,row_map={r['row_index']:i for i,r in enumerate(rows)})
 return t
def balanced_bce(z,y,mask,hard=None):
 parts=[]
 for target in [0,1]:
  mm=mask&(y==target)
  if mm.any():
   loss=torch.nn.functional.binary_cross_entropy_with_logits(z[mm],torch.full_like(z[mm],float(target)),reduction='none');w=1+2*hard[mm].float() if hard is not None else torch.ones_like(loss);parts.append((loss*w).sum()/w.sum())
 return torch.stack(parts).mean() if parts else z.sum()*0
def objective(m,t,aux,temporal,bias,protection=True):
 risk=m(t['context'],t['source']);penalty=4*risk.sigmoid();score=t['scores']-penalty;adv=score-t['no'][:,None]-bias;known=t['allowed']&(t['labels']>=0);pos=known&(t['labels']==1);unsafe=1-t['labels'];bce=balanced_bce(risk,unsafe,known,t['hard']);zero=risk.sum()*0
 if len(aux[0]):src=balanced_bce(m.source_logit(aux[0]),aux[1],torch.ones_like(aux[1],dtype=torch.bool))
 else:src=zero
 logits=torch.cat([(score-bias).masked_fill(~known,-1e4),t['no'][:,None]],1);lp=logits.log_softmax(1);ce=torch.where(t['positive'],-torch.logsumexp(lp[:,:-1].masked_fill(~pos,-1e4),1),-lp[:,-1]);parts=[]
 for y in [True,False]:
  mask=t['supervised']&(t['positive']==y)
  if mask.any():parts.append(ce[mask].mean())
 query=torch.stack(parts).mean() if parts else zero;ranking=[];preserve=[]
 for i in range(len(risk)):
  if pos[i].any():
   good=adv[i,pos[i]].max();neg=adv[i,known[i]&(t['labels'][i]==0)]
   if len(neg):ranking.append(torch.relu(.25+neg-good).mean())
  if protection and t['protect'][i].any():
   good=adv[i,t['protect'][i]].max();preserve.append(torch.relu(.25-good));neg=adv[i,known[i]&(t['labels'][i]==0)]
   if len(neg):preserve.append(torch.relu(.25+neg-good).mean())
 for r in temporal:
  a=t['row_map'].get(r['negative_row']);b=t['row_map'].get(r['positive_row'])
  if a is not None and b is not None:ranking.append(torch.relu(.25+adv[a,r['negative_candidate']]-adv[b,r['positive_candidate']]))
 rank=torch.stack(ranking).mean() if ranking else zero;keep=torch.stack(preserve).mean() if preserve else zero;regular=penalty[pos].square().mean() if pos.any() else zero
 loss=bce+.5*src+.5*query+.5*rank+.02*regular
 if protection:loss=loss+.5*keep
 return loss,dict(candidate_bce=float(bce.detach()),source_bce=float(src.detach()),query=float(query.detach()),ranking=float(rank.detach()),preservation=float(keep.detach()),positive_penalty=float(regular.detach()))
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();d=json.loads((c.OUT/'data_lock.json').read_text())
 for f,h in d['files'].items():assert c.sha(c.OUT/f)==h
 c.save(c.OUT/'training_started.json',dict(actual_backprop=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(c.OUT/'examples.pkl','rb'));aux=pickle.load(open(c.OUT/'source_aux.pkl','rb'));temporal=pickle.load(open(c.OUT/'temporal_rivals.pkl','rb'))
 for i,r in enumerate(rows):r['row_index']=i
 history=[];checks=[];states={};clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   torch.manual_seed(seed);base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==held));teacher,_=loadbase(next(x['path'] for x in p['original_V95_models'] if x['seed']==seed and x['scene']==held));actions=teacher_actions(teacher,p['biases'][str(seed)],p)
   fit=[r for r in rows if r['scene']!=held and r['view']=='extended'];val=[r for r in rows if r['scene']==held and r['frame']<=p['train_end'][held] and r['view']=='extended'];afit=[r for r in aux if r['scene']!=held];aval=[r for r in aux if r['scene']==held and r['frame']<=p['train_end'][held]];tf=[r for r in temporal if r['scene']!=held];tv=[r for r in temporal if r['scene']==held];assert held not in {r['scene'] for r in fit+afit}
   xx=np.concatenate([r['context'][r['allowed']] for r in fit]);ss=np.concatenate([np.concatenate([r['source'][r['allowed']] for r in fit]),np.array([r['source'] for r in afit])]);norm=(xx.mean(0),np.maximum(xx.std(0),.05),ss.mean(0),np.maximum(ss.std(0),.05));m=Safety(norm);assert sum(x.numel() for x in m.parameters())==2226
   aa=batch(fit,base,teacher,actions,p['biases'][str(seed)]);bb=batch(val,base,teacher,actions,p['biases'][str(seed)]);ax=(torch.tensor(np.array([r['source'] for r in afit],np.float32)),torch.tensor([r['label'] for r in afit]));bx=(torch.tensor(np.array([r['source'] for r in aval],np.float32).reshape(-1,18)),torch.tensor([r['label'] for r in aval]));original={k:v.clone() for k,v in base.state_dict().items()};init={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=p['optimizer']['lr'],weight_decay=p['optimizer']['weight_decay']);fold=[];grads=[]
   for ep in range(1,31):
    m.train();opt.zero_grad(set_to_none=True);loss,parts=objective(m,aa,ax,tf,p['biases'][str(seed)]);assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));assert np.isfinite(gn);opt.step();m.eval();grads.append(gn)
    with torch.no_grad():vl,_=objective(m,bb,bx,tv,p['biases'][str(seed)],False)
    assert torch.isfinite(vl);history.append(dict(seed=seed,held_scene=held,epoch=ep,training_loss=float(loss.detach()),validation_loss=float(vl),gradient_norm=gn,**parts));fold.append({k:v.detach().clone() for k,v in m.state_dict().items()})
   assert all(torch.equal(v,original[k]) for k,v in base.state_dict().items());assert max(grads)>0;assert any(not torch.equal(m.state_dict()[k],v) for k,v in init.items() if k not in ['cm','cs','sm','ss']);states[seed,held]=(norm,fold)
   checks.append(dict(seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),fit_natural_queries=len(fit),fit_source_aux=len(afit),fit_temporal_rivals=len(tf),entire_held_video_excluded=True,normalizers_fit_other_videos_only=True,trainable_parameters=2226,gradients_nonzero=True,base_unchanged=True));c.write(c.OUT/'training_history.csv',history);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',seed,held,'loss',round(float(loss.detach()),4),'val',round(float(vl),4),flush=True)
 choices={}
 for seed in p['seeds']:
  vals=[float(np.mean([r['validation_loss'] for r in history if r['seed']==seed and r['epoch']==ep])) for ep in range(1,31)];epoch=int(np.argmin(vals))+1;choices[str(seed)]=dict(epoch=epoch,mean_validation_loss=vals[epoch-1],values=vals)
  for held in p['scenes']:
   norm,fold=states[seed,held];path=c.OUT/'models'/f's{seed}'/f'{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(norm=norm,state_dict=fold[epoch-1],seed=seed,epoch=epoch,held_scene=held,fit_scenes=[r['scene'] for r in p['inputs'] if r['scene']!=held],data_hashes=d['files']),path)
 c.save(c.OUT/'checkpoint_choice.json',choices);c.save(c.OUT/'training_complete.json',dict(checks=checks,actual_backprop=True,seconds=time.perf_counter()-clock,chosen_before_native_metrics=True))
if __name__=='__main__':main()

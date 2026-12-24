"""Actual GT-filtered V129 teacher collection and controlled three-arm backprop."""
import common133 as c
import numpy as np,torch,pickle,json,copy,collections,time
from model129 import load,Adapter
from model95 import load as loadbase
from decoder96 import Decoder
from features import assign
from train129 import batch,objective
from train130 import decision_loss
from train131 import probe_loss
from train127 import teacher_actions as V95_actions
def collect_teacher(base,risk,p,seed,held,lookup):
 wrapper=Adapter(base,risk,1.);kept={};allactions=[];counts=collections.Counter();fit_scenes=[]
 for inp in p['inputs']:
  seq=inp['scene']
  if seq==held:continue
  fit_scenes.append(seq);dec=Decoder({seed:wrapper},{seed:p['biases'][str(seed)]})
  for fr in c.data.records(seq):
   qs=fr['extended'];wrapper.bind(qs);before=len(dec.actions);dec.apply(fr['frame'],fr['outputs'],qs)
   for action in dec.actions[before:]:
    f,n,o=action['frame'],action['new_ID'],action['old_ID'];row=lookup[seq,f,n];j=row['candidate_IDs'].index(o);y=int(row['labels'][j]);survives=dec.aliases[seed].get(n)==o;counts['accepted']+=1;counts[{1:'verified_correct',0:'known_unsafe',-1:'unknown'}[y]]+=1
    if y==1 and survives:kept[seq,f,n]=o;counts['protected']+=1;counts['long_protected']+=int(row['gap_frames'][j]>inp['fps'])
    allactions.append(dict(scene=seq,frame=f,new_ID=n,old_ID=o,label=y,reason=row['reasons'][j],gap_frames=int(row['gap_frames'][j]),survives_current_collision=survives,protected=y==1 and survives))
 assert held not in fit_scenes;assert all(r['scene']!=held for r in allactions)
 c.save(c.OUT/'teacher_targets'/f's{seed}_{held}.json',dict(seed=seed,held_scene=held,fit_scenes=fit_scenes,counts=dict(counts),actions=allactions,teacher_prediction_GT_runtime=False,labels_verified_offline=True));return kept,dict(counts)
def anchor_targets(teacher,t,bias,probe=False):
 with torch.no_grad():z=teacher(t['context'],t['source']);adv=t['scores']-t['no'][:,None]-bias-4*z.sigmoid()
 if not probe:mask=t['protect'].clone()
 else:
  mask=torch.zeros_like(t['allowed'])
  for i in range(len(adv)):
   reward=adv[i].numpy()[None];allowed=t['allowed'][i].numpy()[None]
   for ii,j in assign(reward,allowed):
    if t['labels'][i,j]==1:mask[i,j]=True
 assert not bool((mask&((t['labels']!=1)|~t['allowed'])).any())
 return dict(mask=mask,logits=z.detach().clone())
def distill_loss(m,groups):
 parts=[]
 for t,target in groups:
  if target['mask'].any():
   z=m(t['context'],t['source']);parts.append((z[target['mask']]-target['logits'][target['mask']]).square().mean())
 return torch.stack(parts).mean() if parts else next(m.parameters()).sum()*0
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 c.save(c.OUT/'training_started.json',dict(actual_backprop=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(c.data.OUT/'examples.pkl','rb'));aux=pickle.load(open(c.data.OUT/'source_aux.pkl','rb'));temporal=pickle.load(open(c.data.OUT/'temporal_rivals.pkl','rb'));probes=pickle.load(open(c.parent.OUT/'probe_examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in rows if r['view']=='extended'}
 for i,r in enumerate(rows):r['row_index']=i
 for i,r in enumerate(probes):r['row_index']=1000000+i
 hist=[];checks=[];states={};clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==held));v95,_=loadbase(next(x['path'] for x in p['original_V95_models'] if x['seed']==seed and x['scene']==held));warm,meta=load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==held));v95actions=V95_actions(v95,p['biases'][str(seed)],p);v129actions,teacher_counts=collect_teacher(base,warm,p,seed,held,lookup)
   fit=[r for r in rows if r['scene']!=held and r['view']=='extended'];val=[r for r in rows if r['scene']==held and r['frame']<=p['train_end'][held] and r['view']=='extended'];af=[r for r in aux if r['scene']!=held];av=[r for r in aux if r['scene']==held and r['frame']<=p['train_end'][held]];tf=[r for r in temporal if r['scene']!=held];tv=[r for r in temporal if r['scene']==held];pf=[r for r in probes if r['scene']!=held];assert held not in {r['scene'] for r in fit+af+pf}
   oldbatch=batch(fit,base,v95,v95actions,p['biases'][str(seed)]);newbatch=batch(fit,base,None,v129actions,p['biases'][str(seed)]);bb=batch(val,base,None,{},p['biases'][str(seed)]);pp=batch(pf,base,None,{},p['biases'][str(seed)]);targets=anchor_targets(warm,newbatch,p['biases'][str(seed)]);ptargets=anchor_targets(warm,pp,p['biases'][str(seed)],True);assert int(targets['mask'].sum())==len(v129actions)
   ax=(torch.tensor(np.array([r['source'] for r in af],np.float32)),torch.tensor([r['label'] for r in af]));bx=(torch.tensor(np.array([r['source'] for r in av],np.float32).reshape(-1,18)),torch.tensor([r['label'] for r in av]));original={k:v.clone() for k,v in warm.state_dict().items()};originalbase={k:v.clone() for k,v in base.state_dict().items()}
   for mode in p['modes']:
    torch.manual_seed(seed);m=copy.deepcopy(warm).requires_grad_(True);aa=oldbatch if mode=='V95_guard' else newbatch;opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);fold=[]
    with torch.no_grad():initial_anchor=distill_loss(m,[(newbatch,targets),(pp,ptargets)]);assert float(initial_anchor)==0.
    for ep in range(1,61):
     m.train();opt.zero_grad(set_to_none=True);old,_=objective(m,aa,ax,tf,p['biases'][str(seed)],True);d,_=decision_loss(m,aa,p['biases'][str(seed)]);pr,_=probe_loss(m,pp,p['biases'][str(seed)]);loss=old+d+pr;anchor=loss*0
     if mode=='V129_distill':anchor=distill_loss(m,[(newbatch,targets),(pp,ptargets)]);loss=loss+5*anchor
     assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));assert np.isfinite(gn);opt.step();m.eval()
     with torch.no_grad():vo,_=objective(m,bb,bx,tv,p['biases'][str(seed)],False);vd,_=decision_loss(m,bb,p['biases'][str(seed)]);vl=vo+vd
     assert torch.isfinite(vl);hist.append(dict(mode=mode,seed=seed,held_scene=held,epoch=ep,train_loss=float(loss.detach()),distillation=float(anchor.detach()),validation_loss=float(vl),gradient_norm=gn));fold.append({k:v.detach().clone() for k,v in m.state_dict().items()})
    assert all(torch.equal(m.state_dict()[k],original[k]) for k in ['cm','cs','sm','ss']);assert all(torch.equal(base.state_dict()[k],v) for k,v in originalbase.items());assert all(torch.equal(warm.state_dict()[k],v) for k,v in original.items())
    if mode=='V95_guard':
     ref,_=load(c.parent.OUT/'models/probe_trained'/f's{seed}'/f'{held}.pt');assert all(torch.equal(m.state_dict()[k],v) for k,v in ref.state_dict().items()),(seed,held,'V132control state differs')
    states[mode,seed,held]=(meta,fold);checks.append(dict(mode=mode,seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),teacher_collected_fit_scenes_only=True,teacher_counts=teacher_counts,natural_protected=int(targets['mask'].sum()),probe_protected=int(ptargets['mask'].sum()),original_V95_protected=int(oldbatch['protect'].sum()),base_and_teacher_unchanged=True,normalizers_frozen=True,control_state_exact=mode=='V95_guard',parameters=2226,updates=60));c.write(c.OUT/'training_history.csv',hist);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',mode,seed,held,'trusted',int(targets['mask'].sum()),int(ptargets['mask'].sum()),'val',round(float(vl),4),flush=True)
 choices={}
 for mode in p['modes']:
  choices[mode]={}
  for seed in p['seeds']:
   vals=[float(np.mean([r['validation_loss'] for r in hist if r['mode']==mode and r['seed']==seed and r['epoch']==ep])) for ep in range(1,61)];ep=int(np.argmin(vals))+1;choices[mode][str(seed)]=dict(additional_updates=ep,validation_loss=vals[ep-1],values=vals)
   for held in p['scenes']:
    meta,fold=states[mode,seed,held];path=c.OUT/'models'/mode/f's{seed}'/f'{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(norm=meta['norm'],state_dict=fold[ep-1],seed=seed,epoch=ep,held_scene=held,mode=mode,fit_scenes=[r['scene'] for r in p['inputs'] if r['scene']!=held],teacher_sha256=next(r['sha256'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==held)),path)
 c.save(c.OUT/'checkpoint_choice.json',choices);c.save(c.OUT/'training_complete.json',dict(checks=checks,actual_backprop=True,models=27,seconds=time.perf_counter()-clock,chosen_before_native_metrics=True))
if __name__=='__main__':main()

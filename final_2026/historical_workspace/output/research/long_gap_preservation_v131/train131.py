"""Exact no-probe control versus added clean-positive/hard-negative dropout probes."""
import common131 as c
import torch,numpy as np,pickle,json,copy,time
from model129 import load
from model95 import load as loadbase
from train129 import batch,objective,balanced_bce
from train130 import decision_loss
from train127 import teacher_actions
def probe_loss(m,t,bias):
 z=m(t['context'],t['source']);known=t['allowed']&(t['labels']>=0);risk=balanced_bce(z,1-t['labels'],known,t['hard']);d,parts=decision_loss(m,t,bias);a=t['scores']-t['no'][:,None]-bias-4*z.sigmoid();ranking=[]
 for i in range(len(z)):
  pos=known[i]&(t['labels'][i]==1);neg=known[i]&(t['labels'][i]==0)
  if pos.any() and neg.any() and bool(((t['scores'][i,pos]-t['no'][i]-bias)>0).any()):ranking.append(torch.relu(.25+a[i,neg]-a[i,pos].max()).mean())
 rank=torch.stack(ranking).mean() if ranking else z.sum()*0
 return risk+d+.5*rank,dict(probe_bce=float(risk.detach()),probe_decision=float(d.detach()),probe_ranking=float(rank.detach()))
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();d=json.loads((c.OUT/'probe_data_lock.json').read_text());assert c.sha(d['path'])==d['sha256'];c.save(c.OUT/'training_started.json',dict(actual_backprop=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(c.data.OUT/'examples.pkl','rb'));aux=pickle.load(open(c.data.OUT/'source_aux.pkl','rb'));temporal=pickle.load(open(c.data.OUT/'temporal_rivals.pkl','rb'));probes=pickle.load(open(d['path'],'rb'))
 for i,r in enumerate(rows):r['row_index']=i
 for i,r in enumerate(probes):r['row_index']=1000000+i
 hist=[];checks=[];states={};clock=time.perf_counter();modes=['no_probe','probe_trained']
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==held));teacher,_=loadbase(next(x['path'] for x in p['original_V95_models'] if x['seed']==seed and x['scene']==held));warm,meta=load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==held));actions=teacher_actions(teacher,p['biases'][str(seed)],p)
   fit=[r for r in rows if r['scene']!=held and r['view']=='extended'];val=[r for r in rows if r['scene']==held and r['frame']<=p['train_end'][held] and r['view']=='extended'];af=[r for r in aux if r['scene']!=held];av=[r for r in aux if r['scene']==held and r['frame']<=p['train_end'][held]];tf=[r for r in temporal if r['scene']!=held];tv=[r for r in temporal if r['scene']==held];pf=[r for r in probes if r['scene']!=held];assert held not in {r['scene'] for r in fit+af+pf};assert len(pf)>0
   aa=batch(fit,base,teacher,actions,p['biases'][str(seed)]);bb=batch(val,base,teacher,actions,p['biases'][str(seed)]);pp=batch(pf,base,teacher,{},p['biases'][str(seed)]);ax=(torch.tensor(np.array([r['source'] for r in af],np.float32)),torch.tensor([r['label'] for r in af]));bx=(torch.tensor(np.array([r['source'] for r in av],np.float32).reshape(-1,18)),torch.tensor([r['label'] for r in av]));original={k:v.clone() for k,v in warm.state_dict().items()}
   for mode in modes:
    torch.manual_seed(seed);m=copy.deepcopy(warm).requires_grad_(True);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);fold=[]
    for ep in range(1,61):
     m.train();opt.zero_grad(set_to_none=True);old,_=objective(m,aa,ax,tf,p['biases'][str(seed)],True);dl,_=decision_loss(m,aa,p['biases'][str(seed)]);loss=old+dl;pl=loss*0
     if mode=='probe_trained':pl,_=probe_loss(m,pp,p['biases'][str(seed)]);loss=loss+pl
     assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));assert np.isfinite(gn);opt.step();m.eval()
     with torch.no_grad():vo,_=objective(m,bb,bx,tv,p['biases'][str(seed)],False);vd,_=decision_loss(m,bb,p['biases'][str(seed)]);vl=vo+vd
     hist.append(dict(mode=mode,seed=seed,held_scene=held,epoch=ep,train_loss=float(loss.detach()),probe_loss=float(pl.detach()),validation_loss=float(vl),gradient_norm=gn));fold.append({k:v.detach().clone() for k,v in m.state_dict().items()})
    assert all(torch.equal(m.state_dict()[k],original[k]) for k in ['cm','cs','sm','ss'])
    if mode=='no_probe':
     reference,_=load(c.control.OUT/'models/decision_margin'/f's{seed}'/f'{held}.pt');assert all(torch.equal(m.state_dict()[k],v) for k,v in reference.state_dict().items()),(seed,held,'matched control differs')
    states[mode,seed,held]=(meta,fold);checks.append(dict(mode=mode,seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),fit_probes=len(pf) if mode=='probe_trained' else 0,whole_held_video_excluded=True,normalization_frozen=True,matched_V130_control_state_exact=mode=='no_probe',parameters=2226,updates=60));c.write(c.OUT/'training_history.csv',hist);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',mode,seed,held,'probes',len(pf) if mode=='probe_trained' else 0,'val',round(float(vl),4),flush=True)
 choices={}
 for mode in modes:
  choices[mode]={}
  for seed in p['seeds']:
   vals=[float(np.mean([r['validation_loss'] for r in hist if r['mode']==mode and r['seed']==seed and r['epoch']==ep])) for ep in range(1,61)];ep=int(np.argmin(vals))+1;choices[mode][str(seed)]=dict(additional_updates=ep,validation_loss=vals[ep-1],values=vals)
   for held in p['scenes']:
    meta,fold=states[mode,seed,held];path=c.OUT/'models'/mode/f's{seed}'/f'{held}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(norm=meta['norm'],state_dict=fold[ep-1],seed=seed,epoch=ep,held_scene=held,mode=mode,fit_scenes=[r['scene'] for r in p['inputs'] if r['scene']!=held],probe_data_sha256=d['sha256']),path)
 c.save(c.OUT/'checkpoint_choice.json',choices);c.save(c.OUT/'training_complete.json',dict(checks=checks,actual_backprop=True,models=18,seconds=time.perf_counter()-clock,chosen_before_native_metrics=True))
if __name__=='__main__':main()

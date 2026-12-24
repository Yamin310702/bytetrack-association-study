import common140 as c
import torch,numpy as np,pickle,json,time,collections,copy
from model139 import load
from train139 import loss_group
def tensors(rows):
 x=torch.tensor(np.array([r['features'] for r in rows],np.float32).reshape(-1,72));y=torch.tensor([r['label'] for r in rows]);hard=torch.tensor([r['hard_negative'] for r in rows]);case=[r['case'] for r in rows];known=y>=0;blocked=torch.tensor([r['A0']<=0 for r in rows])&known;groups=collections.defaultdict(list)
 for i,r in enumerate(rows):groups[r['case']].append(i)
 ranking=[(torch.tensor([i for i in ii if y[i]==1]),torch.tensor([i for i in ii if y[i]==0])) for ii in groups.values() if any(y[i]==1 for i in ii) and any(y[i]==0 for i in ii)];return x,y,hard,case,known,blocked,ranking
def objective(m,t):
 x,y,hard,case,known,blocked,ranking=t
 if not len(x):return next(m.parameters()).sum()*0
 z=m(x);a=loss_group(z,y,hard,case,known);b=loss_group(z,y,hard,case,blocked) if bool((y[blocked]==1).any() and (y[blocked]==0).any()) else z.sum()*0;r=torch.stack([torch.relu(.25+z[neg]-z[pos].max()).mean() for pos,neg in ranking]).mean() if ranking else z.sum()*0;return a+.5*b+.5*r
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();extra=json.loads((c.OUT/'enrichment_lock.json').read_text());natural=json.loads((c.parent.OUT/'data_lock.json').read_text());c.save(c.OUT/'training_started.json',dict(additional_updates=200,threshold_fixed90=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);checks=[];hist=[];clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   nf=next(r for r in natural['files'] if r['seed']==seed and r['held_scene']==held);ef=next(r for r in extra['files'] if r['seed']==seed and r['held_scene']==held);assert c.sha(nf['path'])==nf['sha256'] and c.sha(ef['path'])==ef['sha256'];nr=pickle.load(open(nf['path'],'rb'));er=pickle.load(open(ef['path'],'rb'));assert held not in {r['scene'] for r in nr+er};nt=tensors(nr);et=tensors(er);warmfile=next(r for r in p['override_warmstarts'] if r['seed']==seed and r['scene']==held);assert c.sha(warmfile['path'])==warmfile['sha256'];warm,meta=load(warmfile['path']);original={k:v.clone() for k,v in warm.state_dict().items()}
   for mode in p['modes']:
    torch.manual_seed(seed);m=copy.deepcopy(warm).requires_grad_(True);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);maxgn=0.
    for ep in range(1,201):
     opt.zero_grad(set_to_none=True);nat=objective(m,nt);aug=objective(m,et) if mode=='enriched' else nat*0;loss=nat+aug;assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));assert np.isfinite(gn);maxgn=max(maxgn,gn);opt.step();hist.append(dict(mode=mode,seed=seed,held_scene=held,additional_update=ep,total_updates=200+ep,loss=float(loss.detach()),natural_loss=float(nat.detach()),augmentation_loss=float(aug.detach()),gradient_norm=gn))
    assert maxgn>0 and any(not torch.equal(m.state_dict()[k],v) for k,v in original.items() if k not in ['mean','std']);assert torch.equal(m.mean,original['mean']) and torch.equal(m.std,original['std']);assert all(torch.equal(warm.state_dict()[k],v) for k,v in original.items());path=c.OUT/'models'/mode/f's{seed}'/f'{held}.pt';path.parent.mkdir(exist_ok=True,parents=True);torch.save(dict(norm=meta['norm'],state_dict=m.state_dict(),seed=seed,held_scene=held,fit_scenes=nf['fit_scenes'],trained=True,updates=400,additional_updates=200,threshold=.90,mode=mode,natural_sha256=nf['sha256'],enrichment_sha256=ef['sha256'] if mode=='enriched' else None),path);checks.append(dict(mode=mode,seed=seed,held_scene=held,fit_scenes=nf['fit_scenes'],whole_held_video_excluded=True,additional_updates=200,total_updates=400,parameters=1185,normalization_frozen=True,source_models_frozen=True,augmentation_safe_edges=sum(r['label']==1 for r in er) if mode=='enriched' else 0,augmentation_unsafe_edges=sum(r['label']==0 for r in er) if mode=='enriched' else 0,model=str(path),sha256=c.sha(path)));c.write(c.OUT/'training_history.csv',hist);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',mode,seed,held,'loss',round(float(loss.detach()),4),flush=True)
 c.save(c.OUT/'training_complete.json',dict(checks=checks,models=len(checks),actual_backprop=True,seconds=time.perf_counter()-clock,fixed200_additional_updates=True,no_validation_or_metric_selection=True))
if __name__=='__main__':main()

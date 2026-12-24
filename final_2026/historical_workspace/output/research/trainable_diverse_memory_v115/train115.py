import common115 as c
import torch,numpy as np,pickle,json,collections,gc
from model95 import load as teacherload
from model115 import MemoryNet,natural_loss,view_loss
from batches115 import Batches

def chunks(ix,n):return [ix[i:i+n] for i in range(0,len(ix),n)]
def evaluate(m,natural,views,batcher):
 m.eval();vals=[];aux=[]
 with torch.no_grad():
  for jj in chunks(np.arange(len(natural)),16):
   L,_=natural_loss(m,batcher.natural([natural[i] for i in jj]));vals.append((float(L),len(jj)))
  for jj in chunks(np.arange(len(views)),128):
   L,_=view_loss(m,batcher.views([views[i] for i in jj]));aux.append((float(L),len(jj)))
 return sum(x*n for x,n in vals)/max(1,sum(n for x,n in vals))+sum(x*n for x,n in aux)/max(1,sum(n for x,n in aux))

def fit(p,natural,views,validation,seed,mode,epochs,teacherpath,bias,library):
 torch.manual_seed(seed);teacher,_=teacherload(teacherpath);m=MemoryNet(teacher,bias);initial={k:v.clone() for k,v in m.state_dict().items()};vectors,owners,frames,starts=library;batch=Batches(vectors,owners,frames,starts,natural+views,seed+900);valbatch=Batches(vectors,owners,frames,starts,validation[0]+validation[1],seed+901) if validation else None;opt=torch.optim.AdamW([x for x in m.parameters() if x.requires_grad],lr=.001,weight_decay=.0001);order=np.random.default_rng(seed);hist=[];states=[];grad=collections.defaultdict(float)
 for epoch in range(1,epochs+1):
  m.train();ni=chunks(order.permutation(len(natural)),16);vi=chunks(order.permutation(len(views)),128);record=[]
  for step in range(max(len(ni),len(vi))):
   nn=[natural[i] for i in ni[step%len(ni)]];vv=[views[i] for i in vi[step%len(vi)]];opt.zero_grad(set_to_none=True);L,stat=natural_loss(m,batch.natural(nn,mode=='corrupt'));V,vs=view_loss(m,batch.views(vv,mode=='corrupt'));loss=L+V;assert torch.isfinite(loss);loss.backward()
   for name,x in m.named_parameters():
    if not x.requires_grad:assert x.grad is None;continue
    if x.grad is None:continue
    assert torch.isfinite(x.grad).all(),name;key=name.split('.')[0];grad[key]=max(grad[key],float(x.grad.norm()))
   torch.nn.utils.clip_grad_norm_([x for x in m.parameters() if x.requires_grad],5);opt.step();record.append(dict(total=float(loss.detach()),**stat,**vs))
  row=dict(epoch=epoch,**{k:float(np.mean([r[k] for r in record])) for k in record[0]})
  if validation:row['validation_objective']=evaluate(m,*validation,valbatch)
  hist.append(row);states.append({k:v.detach().clone() for k,v in m.state_dict().items() if not k.startswith('teacher.')})
  if epoch%10==0:print('V115 FIT',mode,seed,'epoch',epoch,'train',round(row['total'],4),'validation',round(row.get('validation_objective',0),4),flush=True)
 for k,x in initial.items():
  if k.startswith('teacher.'):assert torch.equal(x,m.state_dict()[k])
 changes={n:float((m.state_dict()[n]-v).norm()) for n,v in initial.items() if not n.startswith('teacher.')};return m,states,hist,dict(grad),changes,batch.corrupt_counts

def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'natural.pkl')==lock['natural_sha256'] and c.sha(c.OUT/'views.pkl')==lock['views_sha256'];c.save(c.OUT/'training_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),data_sha256=c.sha(c.OUT/'data_lock.json'),before_any_training=True));natural=pickle.load((c.OUT/'natural.pkl').open('rb'));views=pickle.load((c.OUT/'views.pkl').open('rb'));vectors,starts,_=c.library();z=np.load(c.OUT/'observation_labels.npz');library=(vectors,z['owners'].copy(),z['frames'].copy(),starts);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);summary=[];files=[]
 for mode in p['modes']:
  for seed in p['seeds']:
   folds=[];hist=[];bias=p['biases'][str(seed)]
   for held in p['selection_scenes']:
    tr=[r for r in natural if r['scene']!=held];tv=[r for r in views if r['scene']!=held];va=[r for r in natural if r['scene']==held and r['frame']<=p['selection_end'][held]];vv=[r for r in views if r['scene']==held and r['frame']<=p['selection_end'][held]];assert all(r['scene']!=held for r in tr+tv);teacherpath=next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held);m,states,h,g,ch,cor=fit(p,tr,tv,(va,vv),seed,mode,30,teacherpath,bias,library);c.write(c.OUT/f'histories/{mode}_s{seed}_{held}.csv',h);folds.append(dict(held=held,states=states,teacher=teacherpath,grad=g,corruption=cor));hist.append(h);del m;gc.collect()
   pooled=[float(np.mean([hh[e]['validation_objective'] for hh in hist])) for e in range(30)];epoch=int(np.argmin(pooled))+1
   for fold in folds:
    path=c.OUT/f'models/{mode}/s{seed}/oof/{fold["held"]}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=fold['states'][epoch-1],teacher_path=fold['teacher'],teacher_bias=bias,mode=mode,seed=seed,epoch=epoch,held_scene=fold['held'],fit_scenes=[s for s in p['training_scenes'] if s!=fold['held']],data_sha256=c.sha(c.OUT/'data_lock.json')),path);files.append(dict(mode=mode,seed=seed,held_scene=fold['held'],path=str(path),sha256=c.sha(path)))
   del folds;gc.collect();teacherpath=next(r['path'] for r in p['models'] if r['seed']==seed and r['scene'] is None);m,states,h,g,ch,cor=fit(p,natural,views,None,seed,mode,epoch,teacherpath,bias,library);path=c.OUT/f'models/{mode}/s{seed}/full.pt';torch.save(dict(state_dict=states[-1],teacher_path=teacherpath,teacher_bias=bias,mode=mode,seed=seed,epoch=epoch,fit_scenes=p['training_scenes'],data_sha256=c.sha(c.OUT/'data_lock.json')),path);files.append(dict(mode=mode,seed=seed,held_scene=None,path=str(path),sha256=c.sha(path)));c.write(c.OUT/f'histories/{mode}_s{seed}_full.csv',h)
   assert all(g.get(key,0)>0 for key in ['projection','feature_norm','slot','candidate','no_match','identity_aux']);r=dict(mode=mode,seed=seed,selected_epoch=epoch,epochs_budget=30,parameters=sum(x.numel() for x in m.parameters() if x.requires_grad),new_branch_gradient_max=g,parameter_L2_changes=ch,corruption_counts=cor,OOF_validation=pooled,full_checkpoint=str(path),sha256=c.sha(path),training_scenes_only=True,teacher_weights_unchanged=True);summary.append(r);c.save(c.OUT/'training_summary_partial.json',summary);print('V115 TRAINED',mode,seed,'selectedepoch',epoch,'params',r['parameters'],flush=True);del m,states;gc.collect()
 c.save(c.OUT/'training_summary.json',summary);c.save(c.OUT/'model_lock.json',dict(files=files,before_any_closed_loop_selection=True));c.verify()
if __name__=='__main__':main()

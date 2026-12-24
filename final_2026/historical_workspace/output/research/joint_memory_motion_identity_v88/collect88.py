import common88 as a
import torch,numpy as np,pickle,json,collections
from model82 import load
from infer82 import letterbox,decode,corrections
from tracker84 import Tracker
from fusion import load as loadrank,scorer
from memory84 import observe,candidate_group
from net88 import token

def main():
 p=a.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);source=pickle.load(open(p['source_examples'],'rb'));wanted={r['case']:r for r in source};model,_=load(p['checkpoint']);rank,_=loadrank(a.b.b.verify()['models'][0]['path']);fn=scorer(rank);owner=a.module('v88_owner',a.ROOT/'recovery_failure_audit_v43/labels.py').owner;collected=[];checks=[]
 for inp in a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];bound=p['boundaries'][seq];assert seq in p['scenes'];spec=next(x for x in p['inputs'] if x['scene']==seq);assert a.sha(spec['path'])==spec['sha256'];z=np.load(spec['path']);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,bound+1)};maps={};tokens={};t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');feature=None;tr=None
  def hook(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   for i,q in enumerate(pool):
    case=f'{seq}:{tt.frame}:{stage}:{q.id}'
    if case not in wanted:continue
    r=wanted[case];group=candidate_group(tt,q,indices,d,v,pred);assert group is not None
    for k in ['memory','quality','candidates','geometry']:assert np.array_equal(group[k],r[k]),(case,k)
    with torch.no_grad():current,norm=token(feature,[q.box],tr)
    old=tokens[q.id];assert old['frame']==q.last_seen;dt=(tt.frame-q.last_seen)/tt.fps
    with torch.no_grad():teacher=model.motion_head(torch.cat((model.visual_norm(torch.cat((torch.nn.functional.normalize(old['roi'][None],dim=1),torch.nn.functional.normalize(current,dim=1),torch.nn.functional.normalize(current,dim=1)-torch.nn.functional.normalize(old['roi'][None],dim=1)),1)),norm,torch.tensor([[dt]],dtype=torch.float32)),1));teacher=(2*torch.tanh(teacher))[0].numpy()
    cc=d[group['indices'],:4].copy();labels=r['labels'].copy();mixed=[];currentgt=gg[tt.frame]
    for j,b in enumerate(cc):
     bb=currentgt[:,2:6].copy();bb[:,2:]+=bb[:,:2];inter=np.maximum(np.minimum(b[2:],bb[:,2:])-np.maximum(b[:2],bb[:,:2]),0).prod(1);area=max(float((b[2:]-b[:2]).prod()),1e-12);ctr=(bb[:,:2]+bb[:,2:])/2;inside=((ctr>b[:2])&(ctr<b[2:])).all(1);multi=int(((currentgt[:,6]!=0)&(currentgt[:,7]==1)&inside&(inter/area>=.2)).sum())>=2;mixed.append(multi)
     if multi:assert labels[j]!=1;labels[j]=0
    target=currentgt[(currentgt[:,1]==r['source_GT'])&(currentgt[:,6]!=0)&(currentgt[:,7]==1)];wh=np.maximum(q.box[2:]-q.box[:2],1.);targetdisp=np.zeros(2,np.float32);motion_ok=False
    if len(target)==1 and owner(q.box,gg[q.last_seen])==r['source_GT']:
     centre=target[0,2:4]+target[0,4:6]/2;targetdisp=((centre-(q.box[:2]+q.box[2:])/2)/wh).astype(np.float32);motion_ok=bool((abs(targetdisp)<=2).all())
    idx=group['indices'];mask=np.array([allowed[i,indices.index(k)] for k in idx]);assert np.array_equal(mask,r['allowed']);complete=all(indices[j] in idx for j in np.flatnonzero(allowed[i]));data={**r,'labels':labels,'unsafe_mixed':np.array(mixed),'old_roi':old['roi'].numpy(),'current_roi':current[0].numpy(),'norm':norm[0].numpy(),'dt':dt,'gap':tt.frame-q.last_seen-1,'source_box':q.box.copy(),'kf_centre':q.filter.x[:2].copy(),'prediction_wh':pred[q.id][2:]-pred[q.id][:2],'candidate_boxes':cc,'base_reward':np.array([reward[i,indices.index(k)] for k in idx],np.float32),'complete':complete,'motion_target':targetdisp,'motion_ok':motion_ok,'motion_teacher':teacher};collected.append(data)
   return reward,allowed
  t.memory_policy=hook
  for f in range(1,bound+1):
   _,x,tr=letterbox(a.b.Path(inp['images'])/f'{f:06d}.jpg')
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=model.detector(x);feature=model.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d);centres,_=corrections(model,t,maps,feature,tr,inp['info']['fps'])
   t.update(d,v,centres);observe(t,d,v)
   updated=[q for q in t.tracks if q.last_seen==f]
   if updated:
    with torch.no_grad():raw_tokens,_=token(feature,[q.box for q in updated],tr)
    for q,rawt in zip(updated,raw_tokens):tokens[q.id]=dict(frame=f,roi=rawt.clone())
   alive={q.id for q in t.tracks};tokens={k:v for k,v in tokens.items() if k in alive};maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5};t.events=[]
   if f%100==0:print('JOINT DATA',seq,f,'groups',len(collected),flush=True)
  checks.append(dict(scene=seq,frames=bound,existing_memory_geometry_inputs_exact=True,GT_offline_only=True))
 collected.sort(key=lambda r:r['case']);assert len(collected)==len(source) and {r['case'] for r in collected}==set(wanted)
 for r in collected:assert r['frame']<=p['boundaries'][r['scene']] and all(f<r['frame'] for f in r['memory_frames'])
 a.OUT.mkdir(exist_ok=True,parents=True)
 with (a.OUT/'examples.pkl').open('wb') as f:pickle.dump(collected,f,pickle.HIGHEST_PROTOCOL)
 stats={}
 for phase in ['train','selection']:
  rr=[r for r in collected if r['phase']==phase];stats[phase]=dict(groups=len(rr),active=sum(r['kind']=='active' for r in rr),lost=sum(r['kind']=='lost' for r in rr),safe_positive_pairs=sum(int((r['labels']==1).sum()) for r in rr),known_negative_pairs=sum(int((r['labels']==0).sum()) for r in rr),unsafe_mixed_pairs=sum(int(r['unsafe_mixed'].sum()) for r in rr),motion_targets=sum(r['motion_ok'] for r in rr),complete_graphs=sum(r['complete'] for r in rr))
 a.save(a.OUT/'data_stats.json',stats);a.save(a.OUT/'collection_checks.json',checks);a.save(a.OUT/'data_lock.json',dict(sha256=a.sha(a.OUT/'examples.pkl'),groups=len(collected),before_training=True,no_DanceTrack_access=True));print(stats)
if __name__=='__main__':main()

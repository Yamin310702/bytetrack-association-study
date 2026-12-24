"""Frozen MOT17 replay with passive instrumentation and explicitly local interventions."""
import common89 as c
import torch,numpy as np,csv,json,collections,gzip,copy
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker,make
from features import assign
from assignment import iou_matrix
from memory84 import observe,candidate_group
from net88 import load as loadjoint,token,Motion
from policy88 import policy

def plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(np.integer,np.floating,np.bool_)):return v.item()
 if isinstance(v,torch.Tensor):return v.detach().cpu().tolist()
 raise TypeError(type(v))
def pick(pairs,indices,pool):return {pool[i].id:indices[j] for i,j in pairs}
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 events=list(csv.DictReader((c.OUT/'switch_events.csv').open()));base,_=load(c.a.verify()['checkpoint']);rank,_=loadrank(c.a.b.b.verify()['models'][0]['path']);fn=scorer(rank)
 models={'V82':None};cfs={}
 for seed in p['seeds']:
  m,_=loadjoint(p['checkpoints'][f'joint_s{seed}']['path'],base);models[f'joint_s{seed}']=m;models[f'motion_only_s{seed}']=m;cf=copy.deepcopy(m);cf.motion=Motion(base).eval().requires_grad_(False);cfs[f'joint_s{seed}']=cf
 allchecks=[];counters=collections.Counter();outputs={};meta=[]
 for inp in c.a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];assert seq in p['scenes'];N=inp['info']['validation_frames'];bound=p['boundaries'][seq];z=np.load(next(r['path'] for r in p['inputs'] if r['scene']==seq));maps={};context={};framectx={};trackers={};rows={k:[] for k in models};focus=collections.defaultdict(set);exact=collections.defaultdict(set)
  for e in events:
   if e['scene']!=seq or e['method']=='V82':continue
   method=e['method'];f=int(e['frame']);prev=int(e['previous_match_frame']);ids=[int(e['old_ID']),int(e['new_ID'])]
   for ff in range(max(1,prev-2),f+1):focus[method,ff].update(ids)
   if e['joint_only_event']=='True':
    for ff in {f,max(1,prev+1)}:exact[method,ff].update(ids)
  tracepath=c.OUT/'traces'/f'{seq}.jsonl.gz';tracepath.parent.mkdir(parents=True,exist_ok=True);fh=gzip.open(tracepath,'wt',encoding='utf-8')
  def emit(kind,method,**r):fh.write(json.dumps(dict(kind=kind,scene=seq,method=method,frame=framectx['frame'],**r),default=plain,separators=(',',':'))+'\n');counters[kind]+=1
  def instrument(name,m,t):
   original=policy(m,context,collections.Counter()) if name.startswith('joint_') else None;capture={}
   if original is not None:
    def hook(mod,args,kwargs,out):
     if capture.get('enabled'):capture['x']=kwargs;capture['o']=out
    def ah(mod,args,out):
     if capture.get('enabled'):capture['att']=out
    m.register_forward_hook(hook,with_kwargs=True);m.attention.register_forward_hook(ah)
   def callback(tt,stage,pool,indices,ov,pred,d,v,before,allowed):
    targets=focus[name,tt.frame];detailed=name.startswith('joint_') and any(q.id in targets for q in pool);groups=[]
    if detailed:
     for i,q in enumerate(pool):
      if not q.confirmed:continue
      g=candidate_group(tt,q,indices,d,v,pred)
      if g is not None and q.id in tt.motion_tokens and all(indices[j] in g['indices'] for j in np.flatnonzero(allowed[i])):groups.append((i,q,g))
    capture.clear();capture['enabled']=detailed
    after,al=original(tt,stage,pool,indices,ov,pred,d,v,before.copy(),allowed.copy()) if original is not None else (before,allowed)
    capture['enabled']=False;assert np.array_equal(al,allowed)
    if not detailed:return after,al
    prior=pick(assign(before,allowed),indices,pool);actual=pick(assign(after,al),indices,pool);changed=[i for i in range(len(pool)) if not np.array_equal(before[i],after[i])];mapping={q.id:(bi,i,g) for bi,(i,q,g) in enumerate(groups)}
    # Baseline motion branch on exactly the same tracker state and same candidate stages.
    cf_pred={tid:b.copy() for tid,b in pred.items()}
    for q in pool:
     centre=framectx['baseline_motion'][name].get(q.id,q.filter.x[:2]);cur=(cf_pred[q.id][:2]+cf_pred[q.id][2:])/2;cf_pred[q.id]+=np.tile(np.asarray(centre)-cur,2)
    cf_ov=iou_matrix([cf_pred[q.id] for q in pool],d[indices,:4]);minimum=tt.config.high_iou if stage=='high' else tt.config.low_iou;cf_allowed=cf_ov>=minimum;pf,qf,cos,modelmask=make(pool,indices,d,v,cf_pred,tt.gallery,tt.frame,tt.fps,cf_ov,cf_allowed);bb=np.log(np.maximum(cf_ov,1e-8)/minimum);cf_reward=np.where(modelmask,np.log(np.maximum(cos,1e-8)/.8),bb);dp,dq=fn(pf,qf);cf_reward[modelmask]+=(dp-dq[:,None])[modelmask]
    with torch.inference_mode():cf_reward,cf_allowed=policy(cfs[name],context,collections.Counter())(tt,stage,pool,indices,cf_ov,cf_pred,d,v,cf_reward,cf_allowed)
    cf_motion=pick(assign(cf_reward,cf_allowed),indices,pool)
    for i,q in enumerate(pool):
     if q.id not in targets:continue
     rowoff=after.copy();rowoff[i]=before[i];ownoff=pick(assign(rowoff,al),indices,pool);rival=[]
     if prior.get(q.id)!=actual.get(q.id):
      for j in changed:
       if j==i:continue
       rr=after.copy();rr[j]=before[j];alt=pick(assign(rr,al),indices,pool)
       if alt.get(q.id)!=actual.get(q.id):rival.append(dict(track_id=pool[j].id,choice=alt.get(q.id),source_last_seen=pool[j].last_seen))
     mem=getattr(tt,'appearance_bank',{}).get(q.id,[]);bank=[{k:s[k] for k in ['frame','box','score','overlap']} for s in mem];record=dict(stage=stage,track_id=q.id,gap=tt.frame-q.last_seen-1,last_seen=q.last_seen,source_box=q.box,source_history=[dict(frame=f,box=b,score=sc) for f,b,sc in q.history],bank=bank,EMA_last_high_frame=tt.gallery.get(q.id,(None,None,None))[2],prediction=pred[q.id],baseline_motion_prediction=cf_pred[q.id],prior_choice=prior.get(q.id),actual_choice=actual.get(q.id),own_head_off_choice=ownoff.get(q.id),baseline_motion_choice=cf_motion.get(q.id),rival_head_off_changes=rival,head_applied=q.id in mapping,candidates=[])
     if q.id in mapping:
      bi,_,g=mapping[q.id];xx=capture['x'];oo=capture['o'];att=capture['att'].squeeze(-1).masked_fill(~xx['memory_mask'][:,None,:],-1e4).softmax(-1);raw=xx['candidates'][bi]@xx['memory'][bi].T
      record['no_match_residual']=float(oo['no_match'][bi]);record['neural_displacement_WH']=oo['displacement'][bi]
     for j,k in enumerate(indices):
      if not allowed[i,j] and ov[i,j]<=0 and k not in {prior.get(q.id),actual.get(q.id)}:continue
      r=dict(det_index=k,box=d[k,:4],score=d[k,4],IoU=ov[i,j],allowed=allowed[i,j],prior_reward=before[i,j],final_reward=after[i,j],baseline_motion_IoU=cf_ov[i,j],baseline_motion_allowed=cf_allowed[i,j],prior_assigned_track=next((tid for tid,kk in prior.items() if kk==k),None),actual_assigned_track=next((tid for tid,kk in actual.items() if kk==k),None))
      if q.id in mapping and k in g['indices']:
       pos=g['indices'].index(k);r.update(pair_residual=float(oo['pair'][bi,pos]),residual_delta=float(oo['residual'][bi,pos]),attention=att[bi,pos,:len(mem)],slot_raw_cosines=raw[pos,:len(mem)])
      record['candidates'].append(r)
     # Compact local counterfactuals: only original extra-event / first-miss frames.
     if q.id in exact[name,tt.frame] and q.id in mapping and len(mem)>1:
      bi,_,g=mapping[q.id];xx=capture['x'];tests=[]
      for label,keep in [('latest_only',[len(mem)-1])]+[(f'remove_slot_{s}',[j for j in range(len(mem)) if j!=s]) for s in range(len(mem))]:
       x={k:v[bi:bi+1].clone() for k,v in xx.items()}
       for k in ['memory','quality']:
        old=x[k][0].clone();x[k].zero_();x[k][0,:len(keep)]=old[keep]
       x['memory_mask'].zero_();x['memory_mask'][0,:len(keep)]=True
       with torch.inference_mode():out=m(**x)
       ar=after.copy()
       for pos,k in enumerate(g['indices']):
        j=indices.index(k)
        if allowed[i,j]:ar[i,j]=before[i,j]+.25*float(out['residual'][0,pos])
       tests.append(dict(intervention=label,removed_slot_frame=mem[int(label.rsplit('_',1)[1])]['frame'] if label.startswith('remove_slot_') else None,choice=pick(assign(ar,al),indices,pool).get(q.id)))
      record['memory_counterfactuals']=tests
     emit('query',name,**record)
    return after,al
   return callback
  for name,m in models.items():
   t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.motion_tokens={};t.memory_policy=instrument(name,m,t);trackers[name]=t
  for f in range(1,N+1):
   _,x,tr=letterbox(c.a.b.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   context.update(feature=feature,transform=tr);framectx.update(frame=f,baseline_motion={})
   for name,t in trackers.items():
    m=models[name]
    with torch.inference_mode():centres,_=corrections(base if m is None else m.motion,t,maps,feature,tr,inp['info']['fps']);bc,_=corrections(base,t,maps,feature,tr,inp['info']['fps']) if name.startswith('joint_') and focus[name,f] else ({},[])
    framectx['baseline_motion'][name]=bc
    targets=focus[name,f];pre={q.id:dict(track_id=q.id,last_seen=q.last_seen,state=q.state,confirmed=q.confirmed,source_box=q.box.copy(),will_expire=f-q.last_seen-1>(t.config.max_missed if q.confirmed else 0)) for q in t.tracks if q.id in targets}
    out=t.update(d,v,centres);beforebank={tid:[s['frame'] for s in ss] for tid,ss in getattr(t,'appearance_bank',{}).items()};observe(t,d,v)
    for ev in t.events:
     if ev['frame']!=f:continue
     q=next((q for q in t.tracks if q.id==ev['track_id']),None);emit('commit',name,**{k:v for k,v in ev.items() if k!='frame'},box=d[ev['det_index'],:4],score=d[ev['det_index'],4],EMA_written=t.gallery.get(ev['track_id'],(None,None,None))[2]==f,bank_written=any(s['frame']==f for s in getattr(t,'appearance_bank',{}).get(ev['track_id'],[])),confirmed=bool(q and q.confirmed))
    for tid in targets:emit('state',name,track_id=tid,pre=pre.get(tid),post_alive=any(q.id==tid for q in t.tracks),assigned_event=next((e for e in t.events if e['frame']==f and e['track_id']==tid),None))
    updated=[q for q in t.tracks if q.last_seen==f]
    if name.startswith('joint_') and updated:
     with torch.inference_mode():rt,_=token(feature,[q.box for q in updated],tr)
     for q,r in zip(updated,rt):t.motion_tokens[q.id]=dict(frame=f,roi=r.clone())
    alive={q.id for q in t.tracks};t.motion_tokens={k:v for k,v in t.motion_tokens.items() if k in alive}
    if f>bound:rows[name].extend([[ff-bound,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
    t.events=[]
   maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
   if f%100==0:print('AUDIT7',seq,f,dict(counters),flush=True)
  fh.close()
  for name,rr in rows.items():
   path=c.OUT/'tracking/validation/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,diagnostic_only=True))
   if name=='V82' or name.startswith('joint_'):
    ref=np.loadtxt(c.a.OUT/'tracking/validation/MOT17/trackers'/name/'data'/f'{seq}.txt',delimiter=',',ndmin=2);ar=np.asarray(rr);assert ar.shape==ref.shape and ar.tobytes()==ref.tobytes(),(seq,name,'instrumentation changed output');allchecks.append(dict(scene=seq,method=name,archive_exact=True))
  c.save(c.OUT/'replay_checks.json',allchecks);meta.append(dict(scene=seq,path=str(tracepath),sha256=c.sha(tracepath)))
 c.save(c.OUT/'trace_files.json',meta);c.save(c.OUT/'methods.json',list(models));c.save(c.OUT/'layout.json',json.loads((c.a.OUT/'layout.json').read_text()));c.save(c.OUT/'trace_counts.json',dict(counters));c.verify();print('AUDIT REPLAY COMPLETE',flush=True)
if __name__=='__main__':main()

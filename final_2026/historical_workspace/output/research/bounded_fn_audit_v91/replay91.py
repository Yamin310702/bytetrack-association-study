"""GT-free passive full-prefix trace. Original assignment routines called exactly once."""
import common91 as c
import torch,numpy as np,json,csv,gzip,pickle,configparser
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
import tracker84 as trmod
from memory84 import observe
from net88 import token
from net90 import load as loadbound
from policy90 import policy
def snapshot(q):return dict(id=q.id,box=q.box.copy(),last_seen=q.last_seen,confirmed=q.confirmed,state=q.state,recent=[(f,b.copy(),s) for f,b,s in q.history[-2:]])
def exportGT(inp,p):
 seq=inp['sequence'];N=p['prefix_end'][seq];rr=[]
 with open(inp['GT']) as fh:
  for r in csv.reader(fh):
   if int(float(r[0]))<=N:rr.append(r)
 rr.sort(key=lambda r:(int(float(r[0])),int(float(r[1]))));root=c.OUT/'evaluation_GT/prefix'/seq;(root/'gt').mkdir(parents=True,exist_ok=True)
 with (root/'gt/gt.txt').open('w',newline='') as fh:csv.writer(fh).writerows(rr)
 ini=configparser.ConfigParser();ini.read(c.a.a.b.Path(inp['images']).parent/'seqinfo.ini');ini['Sequence']['seqLength']=str(N)
 with (root/'seqinfo.ini').open('w') as fh:ini.write(fh)
 return dict(scene=seq,rows=len(rr),path=str(root/'gt/gt.txt'),sha256=c.sha(root/'gt/gt.txt'))
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=load(p['checkpoint']);rank,_=loadrank(c.a.a.b.b.verify()['models'][0]['path']);fn=scorer(rank);models={'V82':None}
 for s in p['seeds']:
  m,_=loadbound(p['models'][f'bound_only_s{s}']['path'],base);assert m.kappa==.75;models[f'bound_only_s{s}']=m;models[f'motion_only_s{s}']=m
 current={};original_assign=trmod.assign;original_match=trmod.match_overlaps;counter=dict(stages=0,frames=0,bounded_edges=0);checks=[];traces=[];gtmanifest=[];layouts={'prefix':{},'internal':{}}
 def emit(r):pickle.dump(r,current['file'],protocol=pickle.HIGHEST_PROTOCOL)
 def logged_assign(reward,allowed):
  pairs=original_assign(reward,allowed);record=current.pop('pending');assert np.array_equal(record['after'],reward) and np.array_equal(record['allowed'],allowed);record['pairs']=pairs;emit(record);counter['stages']+=1;return pairs
 def logged_match(ov,minimum,method):
  pairs=original_match(ov,minimum,method);t=current['tracker'];d=current['detections'];pool=[q for q in t.tracks if not q.confirmed];used={e['det_index'] for e in t.events if e['frame']==t.frame};indices=[int(k) for k in np.flatnonzero(d[:,4]>=t.config.high) if int(k) not in used];assert ov.shape==(len(pool),len(indices));pred=[]
  for q in pool:pred.append(current.get('predictions',{}).get(q.id,q.filter.box()))
  emit(dict(kind='stage',method=current['method'],frame=t.frame,stage='confirmation',ids=[q.id for q in pool],tracks=[snapshot(q) for q in pool],indices=indices,overlap=ov.copy(),allowed=ov>=minimum,before=None,after=None,predictions=np.asarray(pred),minimum=minimum,pairs=pairs));counter['stages']+=1;return pairs
 trmod.assign=logged_assign;trmod.match_overlaps=logged_match
 try:
  for inp in c.inputs():
   seq=inp['sequence'];N=p['prefix_end'][seq];end=p['train_end'][seq];spec=next(x for x in p['cache'] if x['scene']==seq);assert c.sha(spec['path'])==spec['sha256']
   with np.load(spec['path']) as zz:
    offsets=zz['offsets'][:N+1].copy();n=int(offsets[-1]);boxes=zz['boxes'][:n].copy();vectors=zz['reid'][:n].copy()
   ctx={};maps={};trackers={};rows={m:[] for m in models};path=c.OUT/'traces'/f'{seq}.pkl.gz';path.parent.mkdir(parents=True,exist_ok=True)
   with gzip.open(path,'wb',compresslevel=1) as fh:
    current.clear();current.update(file=fh,scene=seq)
    for name,m in models.items():
     t=trmod.Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.motion_tokens={};trackers[name]=t;learned=policy(m,ctx,{}) if name.startswith('bound_only') else None
     # Policy stats must support incrementing missing counters.
     if learned is not None:
      import collections
      learned=policy(m,ctx,collections.Counter())
     def callback(tt,stage,pool,indices,ov,pred,d,v,reward,allowed,_name=name,_policy=learned):
      before=reward.copy();after,al=_policy(tt,stage,pool,indices,ov,pred,d,v,reward,allowed) if _policy is not None else (reward,allowed);assert np.array_equal(al,allowed);minimum=tt.config.high_iou if stage=='high' else tt.config.low_iou;current['predictions']=pred
      if _name.startswith('bound_only'):
       assert np.array_equal(np.sign(before[al]),np.sign(after[al]));counter['bounded_edges']+=int(al.sum())
      current['pending']=dict(kind='stage',method=_name,frame=tt.frame,stage=stage,ids=[q.id for q in pool],tracks=[snapshot(q) for q in pool],indices=list(indices),overlap=ov.copy(),allowed=al.copy(),before=before,after=after.copy(),predictions=np.array([pred[q.id] for q in pool]),minimum=minimum)
      return after,al
     t.memory_policy=callback
    for f in range(1,N+1):
     _,x,tr=letterbox(c.a.a.b.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=offsets[f-1:f+1];d=boxes[lo:hi];v=vectors[lo:hi]
     with torch.inference_mode():raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
     ctx.update(feature=feature,transform=tr)
     for name,t in trackers.items():
      m=models[name];current.update(method=name,tracker=t,detections=d,predictions={});pre=[snapshot(q) for q in t.tracks]
      with torch.inference_mode():centres,_=corrections(base if m is None else m.motion,t,maps,feature,tr,inp['info']['fps']);alternative,_=corrections(base,t,maps,feature,tr,inp['info']['fps']) if name.startswith('bound_only') else ({},[])
      out=t.update(d,v,centres);assert 'pending' not in current;observe(t,d,v);events=[dict(e) for e in t.events if e['frame']==f];emit(dict(kind='frame',method=name,frame=f,pre=pre,post=[snapshot(q) for q in t.tracks],events=events,outputs=np.asarray(out),actual_centres=centres,V82_centres=alternative,config=dict(high=t.config.high,low=t.config.low,high_iou=t.config.high_iou,low_iou=t.config.low_iou,max_missed=t.config.max_missed,low_recovery_gap=t.config.low_recovery_gap)));counter['frames']+=1;rows[name].extend([[ff,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
      updated=[q for q in t.tracks if q.last_seen==f]
      if name.startswith('bound_only') and updated:
       with torch.inference_mode():rt,_=token(feature,[q.box for q in updated],tr)
       for q,r in zip(updated,rt):t.motion_tokens[q.id]=dict(frame=f,roi=r.clone())
      alive={q.id for q in t.tracks};t.motion_tokens={k:v for k,v in t.motion_tokens.items() if k in alive};t.events=[]
     maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
     if f%100==0:print('FN AUDIT7',seq,f,counter,flush=True)
   for name,rr in rows.items():
    full=np.asarray(rr);internal=full[full[:,0]>end].copy();internal[:,0]-=end
    if name=='V82' or name.startswith('bound_only'):
     archive=np.loadtxt(c.a.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert internal.shape==archive.shape and internal.tobytes()==archive.tobytes(),(seq,name,'archive mismatch');checks.append(dict(scene=seq,method=name,internal_archive_exact=True))
    if name=='V82':ref=np.loadtxt(c.a.OUT/'reference_prefix'/f'{seq}.csv',delimiter=',',ndmin=2);assert full.shape==ref.shape and full.tobytes()==ref.tobytes()
    for phase,arr in [('prefix',full),('internal',internal)]:
     target=c.OUT/'tracking'/phase/'MOT17/trackers'/name/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True)
     with target.open('w',newline='') as ff:csv.writer(ff).writerows(arr)
     c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),GT_runtime=False,diagnostic_only=True))
   gtmanifest.append(exportGT(inp,p));layouts['prefix'][seq]=dict(validation_frames=N,first_original_frame=1);layouts['internal'][seq]=dict(validation_frames=N-end,first_original_frame=end+1);traces.append(dict(scene=seq,path=str(path),sha256=c.sha(path)));c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'trace_files.json',traces)
 finally:trmod.assign=original_assign;trmod.match_overlaps=original_match
 c.save(c.OUT/'GT_manifest.json',gtmanifest);c.save(c.OUT/'layouts.json',layouts);c.save(c.OUT/'methods.json',list(models));c.save(c.OUT/'trace_counts.json',counter);c.verify();print('PREFIX FN REPLAY COMPLETE',flush=True)
if __name__=='__main__':main()

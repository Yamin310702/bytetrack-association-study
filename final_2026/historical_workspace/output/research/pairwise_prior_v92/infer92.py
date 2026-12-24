"""GT-free replay of selected models, archived identical controls; settings fixed."""
import common92 as c
import torch,numpy as np,csv,json,collections,shutil
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from memory84 import observe
from net88 import token
from net90 import load as loadnew
from policy90 import policy

def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=load(p['checkpoint']);rank,_=loadrank(c.a.a.b.b.verify()['models'][0]['path']);fn=scorer(rank);models={};locked=[]
 for seed in p['seeds']:
  name=f'pair_rank_s{seed}';path=c.OUT/'models'/f's{seed}/best.pt';m,d=loadnew(path,base);models[name]=m;locked.append(dict(method=name,path=str(path),sha256=c.sha(path),epoch=d['epoch'],kappa=d['kappa']))
 lock=c.OUT/'pre_replay_lock.json'
 if lock.exists():assert json.loads(lock.read_text())['selected']==locked
 else:c.save(lock,dict(selected=locked,before_any_closed_loop_metrics=True))
 controls=['V82']+list(p['controls']);copies=[];layout={};checks=[];coverage=[]
 for inp in c.a.a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];assert seq in p['scenes'];N=p['prefix_end'][seq];end=p['train_end'][seq];layout[seq]=dict(validation_frames=N-end,first_original_frame=end+1)
  for name in controls:
   src=c.a.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt';dest=c.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest);assert c.sha(src)==c.sha(dest);copies.append(dict(scene=seq,method=name,source=str(src),sha256=c.sha(src),exact_copy=True))
  spec=next(x for x in p['inputs'] if x['scene']==seq);assert c.sha(spec['path'])==spec['sha256']
  with np.load(spec['path']) as z:offsets=z['offsets'][:N+1].copy();nn=int(offsets[-1]);boxes=z['boxes'][:nn].copy();vectors=z['reid'][:nn].copy()
  ctx={};maps={};trackers={};rows={m:[] for m in models};events=[];stats={m:collections.Counter() for m in models};base_t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');base_rows=[]
  for name,m in models.items():
   t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.motion_tokens={};t.memory_policy=policy(m,ctx,stats[name]);trackers[name]=t
  for f in range(1,N+1):
   _,x,tr=letterbox(c.a.a.b.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=offsets[f-1:f+1];d=boxes[lo:hi];v=vectors[lo:hi]
   with torch.inference_mode():raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   ctx.update(feature=feature,transform=tr)
   with torch.inference_mode():bc,_=corrections(base,base_t,maps,feature,tr,inp['info']['fps'])
   bout=base_t.update(d,v,bc);base_rows.extend([[ff,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in bout]);base_t.events=[]
   if f==end+1:
    for st in stats.values():st.clear()
   for name,t in trackers.items():
    m=models[name]
    with torch.inference_mode():centres,_=corrections(m.motion,t,maps,feature,tr,inp['info']['fps'])
    out=t.update(d,v,centres);observe(t,d,v);events.extend(dict(method=name,scene=seq,**e) for e in t.events if e['frame']==f);updated=[q for q in t.tracks if q.last_seen==f]
    if updated:
     with torch.inference_mode():rt,_=token(feature,[q.box for q in updated],tr)
     for q,r in zip(updated,rt):t.motion_tokens[q.id]=dict(frame=f,roi=r.clone())
    alive={q.id for q in t.tracks};t.motion_tokens={k:v for k,v in t.motion_tokens.items() if k in alive};t.events=[]
    if f>end:rows[name].extend([[ff-end,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
   maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
   if f%100==0:print('RANK PREFIX',seq,f,'/',N,flush=True)
  ref=np.loadtxt(c.a.OUT/'reference_prefix'/f'{seq}.csv',delimiter=',',ndmin=2);actual=np.asarray(base_rows);assert ref.shape==actual.shape and ref.tobytes()==actual.tobytes();checks.append(dict(scene=seq,full_prefix_V82_reference_exact=True,frames=N,internal_frames=N-end,all_cached_detections_exact=True,GT_runtime=False))
  for name,rr in rows.items():
   path=c.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as fh:csv.writer(fh).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,prefix_only=True));coverage.append(dict(scene=seq,method=name,**dict(stats[name])))
  keys=list(dict.fromkeys(k for r in events for k in r));c.write(c.OUT/'events'/f'{seq}.csv',[{k:r.get(k,None) for k in keys} for r in events]);c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'archived_control_checks.json',copies)
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',controls+list(models));keys=list(dict.fromkeys(k for r in coverage for k in r));c.write(c.OUT/'coverage.csv',[{k:r.get(k,None) for k in keys} for r in coverage]);c.verify()
if __name__=='__main__':main()

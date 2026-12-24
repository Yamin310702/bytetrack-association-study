import common90 as c
import torch,numpy as np,json,csv,collections,configparser,sys
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from memory84 import observe
from net88 import load as loadold,token
from net90 import load as loadnew
from policy88 import policy as oldpolicy
from policy90 import policy as newpolicy
def export_GT(inp,p,layout,gtmeta):
 seq=inp['sequence'];N=p['prefix_end'][seq];end=p['train_end'][seq];gr=[]
 with open(inp['GT']) as fh:
  for r in csv.reader(fh):
   f=int(float(r[0]))
   if end<f<=N:r[0]=str(f-end);gr.append(r)
 gr.sort(key=lambda r:(int(r[0]),int(float(r[1]))));root=c.OUT/'evaluation_GT/internal'/seq;gtpath=root/'gt/gt.txt';gtpath.parent.mkdir(parents=True,exist_ok=True)
 with gtpath.open('w',newline='') as fh:csv.writer(fh).writerows(gr)
 ini=configparser.ConfigParser();ini.read(c.a.b.Path(inp['images']).parent/'seqinfo.ini');ini['Sequence']['seqLength']=str(N-end)
 with (root/'seqinfo.ini').open('w') as fh:ini.write(fh)
 layout[seq]=dict(validation_frames=N-end,first_original_frame=end+1);gtmeta.append(dict(scene=seq,first=end+1,last=N,rows=len(gr),path=str(gtpath),sha256=c.sha(gtpath),GT_row_order_not_assumed=True))
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=load(p['checkpoint']);rank,_=loadrank(c.a.b.b.verify()['models'][0]['path']);fn=scorer(rank);models={'V82':None};selected=[]
 for seed in p['seeds']:
  models[f'V88_s{seed}']=loadold(c.a.OUT/'models/joint'/f's{seed}/best.pt',base)[0]
  for variant in p['variants']:
   name=f'{variant}_s{seed}';path=c.OUT/'models'/variant/f's{seed}/best.pt';models[name]=loadnew(path,base)[0];selected.append(dict(method=name,path=str(path),sha256=c.sha(path),kappa=models[name].kappa,variant=variant))
 if '--resume' in sys.argv:
  locked=json.loads((c.OUT/'pre_replay_lock.json').read_text());assert locked['selected']==selected
 else:c.save(c.OUT/'pre_replay_lock.json',dict(selected=selected,before_any_closed_loop_metrics=True))
 checks=[];layout={};coverage=[];gtmeta=[]
 for inp in c.a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];assert seq in p['scenes'];N=p['prefix_end'][seq];end=p['train_end'][seq]
  if '--resume' in sys.argv:
   prior=json.loads((c.OUT/'pre_metadata_fix_predictions.json').read_text())['files'];paths=[c.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt' for name in models]
   if all(str(path) in prior for path in paths):
    for path in paths:
     assert c.sha(path)==prior[str(path)] and c.sha(path.with_suffix('.json'))==prior[str(path.with_suffix('.json'))];meta=json.loads(path.with_suffix('.json').read_text());assert c.sha(path)==meta['prediction_sha256']
    ref=np.loadtxt(c.OUT/'reference_prefix'/f'{seq}.csv',delimiter=',',ndmin=2);ref=ref[ref[:,0]>end].copy();ref[:,0]-=end;actual=np.loadtxt(paths[0],delimiter=',',ndmin=2);assert ref.shape==actual.shape and ref.tobytes()==actual.tobytes()
    checks.append(dict(scene=seq,V82_prefix_ledger_reference_exact=True,full_prefix_assert_passed_before_original_prediction_export=True,internal_reference_exact_reverified=True,resumed_saved_predictions=True,frames=N,internal_frames=N-end,all_cached_detections_exact=True,no_suffix_frames=True));coverage.extend(dict(scene=seq,method=name,coverage_not_retained_before_metadata_failure=True) for name in models);export_GT(inp,p,layout,gtmeta);c.save(c.OUT/'replay_checks.json',checks);print('RESUMED SAVED SCENE',seq,'hashes+internal reference exact',flush=True);continue
  spec=next(x for x in p['inputs'] if x['scene']==seq);assert c.sha(spec['path'])==spec['sha256'];z=np.load(spec['path']);ctx={};maps={};ts={};stats={name:collections.Counter() for name in models};rows={name:[] for name in models};fullbase=[]
  for name,m in models.items():
   t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.motion_tokens={}
   if m is not None:t.memory_policy=(oldpolicy if name.startswith('V88_') else newpolicy)(m,ctx,stats[name])
   ts[name]=t
  for f in range(1,N+1):
   _,x,tr=letterbox(c.a.b.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   ctx.update(feature=feature,transform=tr)
   if f==end+1:
    for st in stats.values():st.clear()
   for name,t in ts.items():
    m=models[name]
    with torch.inference_mode():centres,_=corrections(base if m is None else m.motion,t,maps,feature,tr,inp['info']['fps'])
    out=t.update(d,v,centres);observe(t,d,v);updated=[q for q in t.tracks if q.last_seen==f]
    if m is not None and updated:
     with torch.inference_mode():rr,_=token(feature,[q.box for q in updated],tr)
     for q,r in zip(updated,rr):t.motion_tokens[q.id]=dict(frame=f,roi=r.clone())
    alive={q.id for q in t.tracks};t.motion_tokens={k:v for k,v in t.motion_tokens.items() if k in alive}
    if name=='V82':fullbase.extend([[ff,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
    if f>end:rows[name].extend([[ff-end,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
    t.events=[]
   maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   if f%100==0:print('PREFIX REPLAY13',seq,f,flush=True)
  reference=np.loadtxt(c.OUT/'reference_prefix'/f'{seq}.csv',delimiter=',',ndmin=2);bb=np.asarray(fullbase);assert bb.shape==reference.shape and bb.tobytes()==reference.tobytes();checks.append(dict(scene=seq,V82_prefix_ledger_reference_exact=True,frames=N,internal_frames=N-end,all_cached_detections_exact=True,no_suffix_frames=True))
  for name,rr in rows.items():
   path=c.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as fh:csv.writer(fh).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,prefix_only=True));coverage.append(dict(scene=seq,method=name,**dict(stats[name])))
  export_GT(inp,p,layout,gtmeta);c.save(c.OUT/'replay_checks.json',checks)
 c.save(c.OUT/'GT_manifest.json',gtmeta);c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',list(models));keys=list(dict.fromkeys(k for r in coverage for k in r));c.write(c.OUT/'coverage.csv',[{k:r.get(k,None) for k in keys} for r in coverage]);c.verify()
if __name__=='__main__':main()

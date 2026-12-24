import common88 as a
import torch,numpy as np,json,csv,collections
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from memory84 import observe
from net88 import load as loadjoint,token
from policy88 import policy

def main():
 p=a.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);model,_=load(p['checkpoint']);rank,_=loadrank(a.b.b.verify()['models'][0]['path']);fn=scorer(rank);models={'V82':None}
 for seed in p['seeds']:
  for mode in p['modes']:models[f'{mode}_s{seed}']=loadjoint(a.OUT/'models'/mode/f's{seed}/best.pt',model)[0]
 allstats=[];checks=[]
 for inp in a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];bound=p['boundaries'][seq];N=inp['info']['validation_frames'];z=np.load(next(r['path'] for r in p['inputs'] if r['scene']==seq));maps={};context={};stats={name:collections.Counter() for name in models};trackers={};rows={name:[] for name in models}
  for name,m in models.items():
   t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.motion_tokens={}
   if m is not None:t.memory_policy=policy(m,context,stats[name])
   trackers[name]=t
  for f in range(1,N+1):
   _,x,tr=letterbox(a.b.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=model.detector(x);feature=model.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   context.update(feature=feature,transform=tr)
   if f==bound+1:
    for st in stats.values():st.clear()
   for name,t in trackers.items():
    m=models[name]
    with torch.inference_mode():centres,_=corrections(model if m is None else m.motion,t,maps,feature,tr,inp['info']['fps'])
    out=t.update(d,v,centres);observe(t,d,v);updated=[q for q in t.tracks if q.last_seen==f]
    if updated:
     with torch.inference_mode():rt,_=token(feature,[q.box for q in updated],tr)
     for q,r in zip(updated,rt):t.motion_tokens[q.id]=dict(frame=f,roi=r.clone())
    alive={q.id for q in t.tracks};t.motion_tokens={k:v for k,v in t.motion_tokens.items() if k in alive}
    if f>bound:rows[name].extend([[ff-bound,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
    t.events=[]
   maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
   if f%100==0:print('JOINT REPLAY7',seq,f,flush=True)
  ref=np.loadtxt(a.b.OUT/'tracking/validation/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);rr=np.asarray(rows['V82']);assert rr.shape==ref.shape and rr.tobytes()==ref.tobytes()
  for name,rr in rows.items():
   path=a.OUT/'tracking/validation/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),GT_runtime=False,gap4=True,no_external_data=True));allstats.append(dict(scene=seq,method=name,**dict(stats[name])))
  checks.append(dict(scene=seq,V82_archive_exact=True,same_fresh_P3_and_detection_boxes=True,GT_offline_only=True,all_training_weights_frozen_for_eval=True));a.save(a.OUT/'replay_checks.json',checks)
 a.save(a.OUT/'methods.json',list(models));a.save(a.OUT/'layout.json',json.loads((a.b.OUT/'layout.json').read_text()));keys=list(dict.fromkeys(k for r in allstats for k in r));a.write(a.OUT/'coverage.csv',[{k:r.get(k,0) for k in keys} for r in allstats]);a.verify()
if __name__=='__main__':main()

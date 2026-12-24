import bootstrap84 as c
import torch,numpy as np,json,csv,collections,time
from model82 import load as loadmotion
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from memory84 import observe,policy
from net84 import load

def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);parent=c.b.c.verify();motion,_=loadmotion(p['checkpoint']);base,_=loadrank(c.b.verify()['models'][0]['path']);fn=scorer(base);models={'V82':None};modes={'V82':None}
 for seed in p['branch_seeds']:
  for mode in ['single','memory8']:
   name=f'{mode}_s{seed}';models[name]=load(c.OUT/'models'/mode/f's{seed}'/'best.pt')[0];modes[name]=mode
 checks=[];methods=[];layout={};allstats=[];bankstats=[]
 for e in parent['full_inputs']:
  seq=e['sequence'];info=e['info'];first=p['boundaries'][seq]+1;last=info['validation_frames'];spec=next(x for x in p['inputs'] if x['scene']==seq);assert c.sha(spec['path'])==spec['sha256'];z=np.load(spec['path']);maps={};ts={};stats={a:collections.Counter() for a in models};rows={a:[] for a in models};layout[seq]=dict(validation_frames=last-first+1,first_original_frame=first)
  for name,m in models.items():
   t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.memory_policy=policy(m,modes[name],stats[name]) if m is not None else None;ts[name]=t
  for f in range(1,last+1):
   _,x,tr=letterbox(c.Path(e['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=motion.detector(x);feature=motion.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   if f==first:
    for value in stats.values():value.clear()
   for name,t in ts.items():
    with torch.inference_mode():centres,_=corrections(motion,t,maps,feature,tr,info['fps'])
    out=t.update(d,v,centres)
    if f>=first:rows[name].extend([[ff-first+1,tid,left,top,right-left,bottom-top,score,-1,-1,-1] for ff,tid,left,top,right,bottom,score in out])
    before=sum(len(h) for h in getattr(t,'appearance_bank',{}).values());observe(t,d,v);after=sum(len(h) for h in t.appearance_bank.values());
    if f>=first:bankstats.append(dict(scene=seq,arm=name,frame=f,bank_tracks=len(t.appearance_bank),ready_tracks=sum(len(h)>=2 for h in t.appearance_bank.values()),stored_slots=after))
    t.events=[]
   maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   if f%100==0:print('REPLAY ALL7',seq,f,flush=True)
  ref=c.b.OUT/'tracking/validation/MOT17/trackers'/f'joint_motion_s{p["seed_base"]}'/'data'/f'{seq}.txt';aa=np.asarray(rows['V82']);bb=np.loadtxt(ref,delimiter=',',ndmin=2);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes();checks.append(dict(scene=seq,frames=last,V82_archive_exact=True,all7_same_detector_features=True,GT_runtime=False))
  for name,rr in rows.items():
   method='V82' if name=='V82' else name;path=c.OUT/'tracking/validation/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),cache_sha256=c.sha(spec['path']),GT_runtime=False));methods.append(method);allstats.append(dict(scene=seq,arm=name,**dict(stats[name])))
  c.save(c.OUT/'replay_checks.json',checks);print('SCENE ALL7 COMPLETE',seq,flush=True)
 c.save(c.OUT/'methods.json',list(dict.fromkeys(methods)));c.save(c.OUT/'layout.json',layout);c.write(c.OUT/'memory_actions.csv',allstats);c.write(c.OUT/'bank_coverage.csv',bankstats);c.verify()
if __name__=='__main__':main()

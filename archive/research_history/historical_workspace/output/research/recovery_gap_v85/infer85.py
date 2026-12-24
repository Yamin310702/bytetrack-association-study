import common85 as a
import torch,numpy as np,json,csv,collections
from model82 import load
from infer82 import letterbox,decode,corrections
from tracker84 import Tracker
from fusion import load as loadrank,scorer

def main():
 p=a.verify();old=a.c.verify();parent=a.c.b.c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);motion,_=load(p['detector_motion_checkpoint']);rank,_=loadrank(a.c.b.verify()['models'][0]['path']);fn=scorer(rank);checks=[];newactions=[];baselineactions=[]
 for inp in parent['full_inputs']:
  seq=inp['sequence'];last=inp['info']['validation_frames'];bound=p['boundaries'][seq];spec=next(x for x in p['data'] if x['scene']==seq);assert a.sha(spec['path'])==spec['sha256'];z=np.load(spec['path']);maps={};trackers={m:Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=p['max_low_gaps'][m],gate_mode='baseline') for m in p['methods']};rows={m:[] for m in trackers}
  for f in range(1,last+1):
   _,x,tr=letterbox(a.c.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=motion.detector(x);feature=motion.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   for method,t in trackers.items():
    with torch.inference_mode():centres,_=corrections(motion,t,maps,feature,tr,inp['info']['fps'])
    out=t.update(d,v,centres)
    if f>bound:rows[method].extend([[ff-bound,tid,left,top,right-left,bottom-top,score,-1,-1,-1] for ff,tid,left,top,right,bottom,score in out])
    for ev in t.events:
     if ev['frame']==f and ev['stage']=='recovery' and f>bound:
      (newactions if method=='gap16' else baselineactions).append(dict(method=method,scene=seq,**ev,missing_gap=ev['elapsed']-1))
    t.events=[]
   maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   if f%100==0:print('GAP REPLAY',seq,f,flush=True)
  base=np.asarray(rows['V82']);ref=np.loadtxt(a.c.OUT/'tracking/validation/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);assert base.shape==ref.shape and base.tobytes()==ref.tobytes()
  for method,rr in rows.items():
   path=a.OUT/'tracking/validation/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),GT_runtime=False,own_history_fresh_motion=True,low_recovery_gap=p['max_low_gaps'][method]))
  checks.append(dict(scene=seq,V82_archive_exact=True,fresh_P3_decode_exact=True,only_gap_limit_differs=True));a.save(a.OUT/'replay_checks.json',checks)
 a.save(a.OUT/'methods.json',p['methods']);a.save(a.OUT/'layout.json',json.loads((a.c.OUT/'layout.json').read_text()));a.write(a.OUT/'recovery_actions.csv',baselineactions+newactions);a.verify()
if __name__=='__main__':main()

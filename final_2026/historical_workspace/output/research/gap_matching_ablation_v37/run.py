"""Frozen cache/model inference. GT is never read by this tracker runner."""
import common as c
import argparse,json,csv,gzip

def main(gap):
 plan=c.verify();assert gap in plan['gaps'];c.setup();import torch,numpy as np
 from gap_tracker import Tracker
 from network import load,scorer
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);root=c.OUT/'tracking/validation';checks=[]
 for e in c.entries(gap,plan):
  score=scorer(load(e['path'])[0]) if e['arm']=='Learned' else None
  for info in plan['inputs']:
   seq=info['sequence'];target=root/'MOT17/trackers'/e['variant']/'data'/f'{seq}.txt';meta=target.with_suffix('.json');assert c.sha(info['cache'])==info['cache_sha256'] and c.sha(info['features'])==info['features_sha256']
   if meta.exists():assert c.sha(target)==json.loads(meta.read_text())['prediction_sha256'];continue
   z=np.load(info['cache']);v=np.load(info['features'])['reid'];assert len(v)==len(z['boxes']);t=Tracker(info['info']['fps'],e['arm'],score,max_low_gap=gap);rows=[];events=[];inventory=[]
   for f in range(1,info['info']['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];past={q.id:[dict(frame=h[0],box=h[1].tolist(),score=h[2]) for h in q.history[-2:]] for q in t.tracks};before=len(t.events);out=t.update(d,v[lo:hi]);rows.extend([[ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1] for ff,tid,x,y,x2,y2,ss in out]);inventory.append([f,int(hi-lo),len(out)])
    for event in t.events[before:]:
     if event['stage']!='recovery':continue
     assert 1<=event['elapsed']-1<=gap;k=event['det_index'];events.append(dict(event,sequence=seq,variant=e['variant'],gap=gap,arm=e['arm'],seed=e['seed'],past=past[event['track_id']],box=d[k,:4].tolist(),score=float(d[k,4])))
    if f%200==0:print('TRACK',e['variant'],seq,f,flush=True)
   parity=False
   if gap==1:
    ref=c.V31/'results/tracking/validation/MOT17/trackers'/f's{e["seed"] or 20261201}_r640_{e["arm"]}'/'data'/f'{seq}.txt';a=np.loadtxt(ref,delimiter=',',ndmin=2);b=np.asarray(rows,float);assert a.shape==b.shape and a.tobytes()==b.tobytes(),'Original gap1 rollout mismatch';parity=True
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
   with target.with_suffix('.frames.csv').open('w',newline='') as h:w=csv.writer(h);w.writerow(['frame','detections','outputs']);w.writerows(inventory)
   eventpath=c.OUT/'recovery_events'/e['variant']/f'{seq}.json.gz';eventpath.parent.mkdir(parents=True,exist_ok=True)
   with gzip.open(eventpath,'wt') as h:json.dump(events,h)
   c.save(meta,dict(prediction_sha256=c.sha(target),cache_sha256=info['cache_sha256'],features_sha256=info['features_sha256'],MLP_sha256=e.get('sha256'),GT_used=False,variant=e,frames=info['info']['validation_frames'],outputs=len(rows),recovery_events=len(events),original_gap1_byte_exact=parity));checks.append(dict(variant=e['variant'],sequence=seq,parity=parity));print('DONE',e['variant'],seq,len(events),'recovery matches',flush=True)
 c.verify();c.save(c.OUT/'completion'/f'g{gap}.json',dict(gap=gap,complete=True,checks=checks))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--gap',type=int,required=True);a=p.parse_args();main(a.gap)

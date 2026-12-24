"""One forward only; immutable imported V86 rule, no GT access."""
import common87 as a
import json,configparser,torch,numpy as np,csv,collections,datetime
from model82 import load
from infer82 import letterbox,decode,encode,corrections
from tracker86 import Tracker
from policies86 import gate_policy
from fusion import load as loadrank,scorer

def main():
 p=a.verify();assert not (a.OUT/'forward_started.json').exists(),'This one-time forward has already started; never rerun or delete its lock';receipt=json.loads((a.OUT/'external_extraction.json').read_text());assert receipt['protocol_sha256']==a.sha(a.OUT/'frozen_plan.json');assert receipt['selected']==p['selected'];root=a.c.Path(p['data_root'])/'train'/p['selected'];cfg=configparser.ConfigParser();cfg.read(root/'seqinfo.ini');q=cfg['Sequence'];N=int(q['seqLength']);fps=float(q['frameRate']);assert all((root/'img1'/f'{f:08d}.jpg').exists() for f in range(1,N+1))
 a.save(a.OUT/'forward_started.json',dict(started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=a.sha(a.OUT/'frozen_plan.json'),sequence=p['selected'],frames=N,fps=fps,width=int(q['imWidth']),height=int(q['imHeight']),methods=p['methods'],GT_runtime=False))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);model,_=load(p['checkpoint']);rank,_=loadrank(p['ranker']);fn=scorer(rank);enc=a.module('v87_fixed_encoder',a.ROOT/'neural_recovery_reid/encoder.py');reid=enc.build();maps={};trackers={m:Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for m in p['methods']};rows={m:[] for m in trackers};stats=collections.Counter();gate_local=[];gate=gate_policy(stats,gate_local);added=[]
 def counted_gate(t,stage,pool,indices,d,v,pred,ov,allowed):
  if stage in ['high','recovery']:
   eligible=[i for i,q in enumerate(pool) if q.confirmed and t.frame-q.last_seen-1>=1 and q.id in t.gallery];stats['eligible_lost_row_stage_calls']+=len(eligible);stats['original_rejected_edges_in_these_rows']+=int((~allowed[eligible]).sum()) if eligible else 0
  return gate(t,stage,pool,indices,d,v,pred,ov,allowed)
 trackers['gate_only'].candidate_gate_policy=counted_gate
 for f in range(1,N+1):
  im,x,tr=letterbox(root/'img1'/f'{f:08d}.jpg')
  with torch.inference_mode():raw=model.detector(x);feature=model.features[0].detach().clone();d=decode(raw,tr);v=encode(enc,reid,im,d)
  for method,t in trackers.items():
   with torch.inference_mode():centres,_=corrections(model,t,maps,feature,tr,fps)
   gate_local.clear();out=t.update(d,v,centres);rows[method].extend([[ff,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
   if method=='gate_only':
    chosen={(e['track_id'],e['det_index'],e['stage']) for e in t.events if e['frame']==f and e['stage']!='birth'}
    for r in gate_local:added.append(dict(**r,selected=(r['source_track'],r['det_index'],r['stage']) in chosen))
   t.events=[]
  maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
  if f%100==0:print('ONE-TIME',p['selected'],f,'/',N,flush=True)
 for method,rr in rows.items():
  path=a.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{p["selected"]}.txt';path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
  a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),same_fresh_detections_OSNet_P3=True,own_history_motion=True,GT_runtime=False))
 a.save(a.OUT/'layout.json',{p['selected']:dict(validation_frames=N,first_original_frame=1)});a.save(a.OUT/'added_gate_edges.json',added);a.save(a.OUT/'gate_opportunities.json',dict(stats));a.verify();a.save(a.OUT/'forward_complete.json',dict(completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),one_forward=True,frames=N,protocol_sha256=a.sha(a.OUT/'frozen_plan.json')));print('ONE-TIME FORWARD COMPLETE',flush=True)
if __name__=='__main__':main()

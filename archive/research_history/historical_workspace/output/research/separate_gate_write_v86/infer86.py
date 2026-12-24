import common86 as a
import torch,numpy as np,csv,json,collections
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker86 import Tracker
from memory84 import observe
from policies86 import gate_policy,keep_unoverlapped,guarded_observe

def main():
 p=a.verify();parent=a.c.b.c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);model,_=load(p['checkpoint']);rank,_=loadrank(a.c.b.verify()['models'][0]['path']);fn=scorer(rank);checks=[];gate_records=[];write_records=[];bank_records=[];statsrows=[]
 for inp in parent['full_inputs']:
  seq=inp['sequence'];bound=p['boundaries'][seq];N=inp['info']['validation_frames'];z=np.load(next(r['path'] for r in p['data'] if r['scene']==seq));ts={name:Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline') for name in p['methods']};stats={name:collections.Counter() for name in ts};gate_local=[];ts['gate_only'].candidate_gate_policy=gate_policy(stats['gate_only'],gate_local);ts['overlap_hold'].appearance_write_policy=keep_unoverlapped
  for name,t in ts.items():t.appearance_write_stats=stats[name]
  rows={name:[] for name in ts};maps={}
  for f in range(1,N+1):
   _,x,tr=letterbox(a.c.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=model.detector(x);feature=model.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
   if f==bound+1:
    for value in stats.values():value.clear()
   for name,t in ts.items():
    with torch.inference_mode():centres,_=corrections(model,t,maps,feature,tr,inp['info']['fps'])
    prior_gallery={tid:(ema.copy(),last.copy(),when) for tid,(ema,last,when) in t.gallery.items()} if name=='overlap_hold' else None;gate_local.clear();out=t.update(d,v,centres)
    events=[e for e in t.events if e['frame']==f];assigned={(e['track_id'],e['det_index'],e['stage']) for e in events if e['stage']!='birth'}
    if name=='gate_only':
     for r in gate_local:
      if f>bound:gate_records.append(dict(scene=seq,**r,selected=(r['source_track'],r['det_index'],r['stage']) in assigned))
    if name=='overlap_hold':
     for e in events:
      if e['stage'] not in ['birth','high','confirmation']:continue
      k=e['det_index'];tid=e['track_id']
      if not t.appearance_keep[k]:
       if tid in prior_gallery:
        before=prior_gallery[tid];after=t.gallery[tid];assert np.array_equal(before[0],after[0]) and np.array_equal(before[1],after[1]) and before[2]==after[2]
       else:assert tid not in t.gallery
      if f>bound:write_records.append(dict(scene=seq,frame=f,track_id=tid,stage=e['stage'],det_index=k,write_allowed=bool(t.appearance_keep[k]),candidate_box=d[k,:4].tolist(),held_existing_gallery=tid in prior_gallery and not t.appearance_keep[k]))
    before=sum(len(h) for h in getattr(t,'appearance_bank',{}).values())
    if name=='overlap_hold':guarded_observe(t,d,v,observe)
    else:observe(t,d,v)
    if f>bound:
     rows[name].extend([[ff-bound,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out]);bank_records.append(dict(scene=seq,method=name,frame=f,slots=sum(len(h) for h in t.appearance_bank.values()),ready=sum(len(h)>=2 for h in t.appearance_bank.values())))
    t.events=[]
   maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
   if f%100==0:print('SEPARATE ARMS',seq,f,flush=True)
  ref=np.loadtxt(a.c.OUT/'tracking/validation/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);rr=np.asarray(rows['V82']);assert rr.shape==ref.shape and rr.tobytes()==ref.tobytes()
  for name,rr in rows.items():
   path=a.OUT/'tracking/validation/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),GT_runtime=False,own_history_motion=True,gap=4,gate_policy=name=='gate_only',write_filter=name=='overlap_hold'));statsrows.append(dict(scene=seq,method=name,**dict(stats[name])))
  checks.append(dict(scene=seq,V82_archive_exact=True,same_fresh_P3_decode=True,never_combined_gate_and_write_policies=True,gap4_all_arms=True,blocked_gallery_held_exact=True));a.save(a.OUT/'replay_checks.json',checks)
 a.save(a.OUT/'methods.json',p['methods']);a.save(a.OUT/'layout.json',json.loads((a.c.OUT/'layout.json').read_text()));a.save(a.OUT/'added_gate_edges.json',gate_records);a.save(a.OUT/'appearance_writes.json',write_records);a.write(a.OUT/'bank_counts.csv',bank_records)
 keys=list(dict.fromkeys(k for r in statsrows for k in r));a.write(a.OUT/'policy_counts.csv',[{k:r.get(k,0) for k in keys} for r in statsrows]);a.verify()
if __name__=='__main__':main()

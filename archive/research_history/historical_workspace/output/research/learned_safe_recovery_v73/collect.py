import common as c
import torch,numpy as np,json,csv,hashlib,collections,pickle
from fusion import load,scorer
from tracker import Tracker
from proposals import propose,NAMES
def write_predictions(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
 c.save(path.with_suffix('.json'),dict(sha256=c.sha(path)))
def main():
 p=c.verify();torch.set_num_threads(1);original=c.module('v73_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v73_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;proposals=[];checks=[]
 for e in p['full_inputs']:
  seq=e['sequence'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,e['info']['validation_frames']+1)};oc={}
  def own(f,b):
   key=(int(f),np.asarray(b,np.float64).tobytes())
   if key not in oc:oc[key]=owner(b,gg[int(f)])
   return oc[key]
  for seed in p['seeds']:
   entry=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==seq);assert c.sha(entry['path'])==entry['sha256']
   with np.load(entry['path']) as zz:z={k:zz[k] for k in zz.files}
   m,_=load(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(m);t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');plain=original(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');snaps=[];allrows=[]
   def observe(tt,pred,d,v,ut,ud,out):
    for r in propose(tt,pred,d,v,ut,ud,out,fn):
     source=next(t for t in tt.tracks if t.id==r['track_id']);g=tt.gallery[source.id];gh=next((h for h in source.history if h[0]==g[2]),None);snaps.append(dict(**r,source_history=[(int(f),b.copy()) for f,b,sc in source.history[-2:]],gallery_frame=int(g[2]),gallery_box=gh[1].copy() if gh else None,det_box=d[r['det_index'],:4].copy()))
    return []
   t.late_policy=observe
   for f in range(1,e['info']['validation_frames']+1):
    snaps.clear();lo,hi=z['offsets'][f-1:f+1];a=np.asarray(t.update(z['boxes'][lo:hi],z['reid'][lo:hi]),float);b=np.asarray(plain.update(z['boxes'][lo:hi],z['reid'][lo:hi]),float);assert a.shape==b.shape and a.tobytes()==b.tobytes();allrows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in a])
    for r in snaps:
     # Labels below are computed AFTER normal tracking; no GT returned to the callback.
     recent=[own(ff,b) for ff,b in r.pop('source_history')];gf=r.pop('gallery_frame');gb=r.pop('gallery_box');go=own(gf,gb) if gb is not None else None;source=recent[0] if r['confirmed'] and len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==go else recent[-1] if not r['confirmed'] and recent[-1] is not None and recent[-1]==go else None;target=own(f,r.pop('det_box'));phase='train' if f<=p['train_boundaries'][seq] else 'selection';key=f"{seed}|{seq}|{f}|{r['track_id']}|{r['det_index']}";r.update(seed=seed,sequence=seq,frame=f,phase=phase,source_GT=source,target_GT=target,sampling_hash=hashlib.sha256(key.encode()).hexdigest());proposals.append(r)
   for phase in ['train','selection']:
    start,end=(1,p['train_boundaries'][seq]) if phase=='train' else (p['train_boundaries'][seq]+1,e['info']['validation_frames']);rows=[[int(r[0])-start+1,*r[1:]] for r in allrows if start<=r[0]<=end];write_predictions(c.OUT/'label_tracking'/phase/'MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt',rows)
   checks.append(dict(seed=seed,sequence=seq,frames=e['info']['validation_frames'],GT_free_observer_original_exact=True));print('COLLECT',seed,seq,'proposals',len(proposals),flush=True)
 selected=[]
 for seq in p['train_scenes']:
  for phase in ['train','selection']:
   for confirmed in [False,True]:
    rr=sorted([r for r in proposals if r['sequence']==seq and r['phase']==phase and r['confirmed']==confirmed],key=lambda r:r['sampling_hash']);selected.extend(rr[:60 if phase=='train' else 30])
 for i,r in enumerate(selected):r['case']=f'e{i:04d}'
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(selected,h,protocol=5)
 c.save(c.OUT/'examples_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl')));c.save(c.OUT/'examples_metadata.json',[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items() if k!='features'} for r in selected]);c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'collection_stats.json',dict(proposals_seen=len(proposals),selected=len(selected),by_phase=dict(collections.Counter(r['phase'] for r in selected)),by_type=dict(collections.Counter('confirmed' if r['confirmed'] else 'tentative' for r in selected))));c.save(c.OUT/'feature_names.json',NAMES);c.verify();print('SELECTED',len(selected),flush=True)
if __name__=='__main__':main()

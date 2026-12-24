import common as c
import torch,numpy as np,json,pickle,hashlib,collections
from fusion import load,scorer
from tracker import Tracker
from proposals import propose
def main():
 p=c.verify();torch.set_num_threads(1);parent=c.ROOT/'learned_safe_recovery_v73/results';original=pickle.load((parent/'examples.pkl').open('rb'));oldhash={r['sampling_hash'] for r in original};targets=json.loads((c.OUT/'training_native_targets.json').read_text());owner=c.module('v74_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;pool=[];checks=[]
 for e in p['full_inputs']:
  seq=e['sequence'];end=p['train_boundaries'][seq];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=end];gg={f:gt[gt[:,0]==f] for f in range(1,end+1)};memo={}
  def own(f,b):
   assert f<=end;key=(int(f),np.asarray(b,np.float64).tobytes())
   if key not in memo:memo[key]=owner(b,gg[int(f)])
   return memo[key]
  for seed in p['seeds']:
   entry=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==seq)
   with np.load(entry['path']) as zz:z={k:zz[k] for k in zz.files}
   m,_=load(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(m);t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');snaps=[];rows=[]
   def observe(tt,pred,d,v,ut,ud,out):
    for r in propose(tt,pred,d,v,ut,ud,out,fn):
     s=next(s for s in tt.tracks if s.id==r['track_id']);g=tt.gallery[s.id];gh=next((h for h in s.history if h[0]==g[2]),None);snaps.append(dict(**r,recent=[(int(f),b.copy()) for f,b,sc in s.history[-2:]],gf=g[2],gb=gh[1].copy() if gh else None,db=d[r['det_index'],:4].copy()))
    return []
   t.late_policy=observe
   for f in range(1,end+1):
    snaps.clear();lo,hi=z['offsets'][f-1:f+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);target=targets[f'{seed}|{seq}|{f}']
    for r in snaps:
     oo=[own(ff,b) for ff,b in r.pop('recent')];gf=r.pop('gf');gb=r.pop('gb');go=own(gf,gb) if gb is not None else None;source=oo[0] if r['confirmed'] and len(oo)==2 and oo[0] is not None and oo[0]==oo[1]==go else oo[-1] if not r['confirmed'] and oo[-1] is not None and oo[-1]==go else None;dest=own(f,r.pop('db'));key=f"{seed}|{seq}|{f}|{r['track_id']}|{r['det_index']}";hs=hashlib.sha256(key.encode()).hexdigest()
     if hs in oldhash or source is None or source!=dest or dest not in target['FN']:continue
     previous=target['previous'].get(str(dest))
     if previous is not None and previous!=r['track_id']:continue
     r.update(seed=seed,sequence=seq,frame=f,phase='train',source_GT=source,target_GT=dest,sampling_hash=hs);pool.append(r)
   ref=np.loadtxt(parent/'label_tracking/train/MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);a=np.asarray(rows);assert a.shape==ref.shape and a.tobytes()==ref.tobytes();checks.append(dict(seed=seed,sequence=seq,frames=end,prefix_archive_exact=True,no_validation_frames_processed=True));print('EXTRA TRAIN',seed,seq,'eligible',len(pool),flush=True)
 selected=[]
 for seq in p['train_scenes']:
  seen=set();rr=[]
  for r in sorted([r for r in pool if r['sequence']==seq],key=lambda r:r['sampling_hash']):
   key=(r['target_GT'],r['confirmed'],(r['frame']-1)//10)
   if key in seen:continue
   seen.add(key);rr.append(r)
  selected.extend(rr[:60])
 for i,r in enumerate(selected):r['case']=f'x{i:04d}'
 with (c.OUT/'extra_examples.pkl').open('wb') as h:pickle.dump(selected,h,protocol=5)
 # simulate.py expects this lock name for the EXTRA contexts only.
 c.save(c.OUT/'examples_lock.json',dict(sha256=c.sha(c.OUT/'extra_examples.pkl')));c.save(c.OUT/'extra_metadata.json',[{k:v for k,v in r.items() if k!='features'} for r in selected]);c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'extra_collection_stats.json',dict(eligible_training_candidates=len(pool),selected_extra=len(selected),no_validation_resampling=True));print('EXTRA SELECTED',len(selected),flush=True);c.verify()
if __name__=='__main__':main()

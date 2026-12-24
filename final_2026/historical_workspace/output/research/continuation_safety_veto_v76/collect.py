import boot as b
import torch,numpy as np,pickle,csv,collections
from fusion import load as loadbase,scorer
from model import load,choose
from tracker import Tracker
from proposals import propose
from assignment import iou_matrix
def export(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
 b.save(path.with_suffix('.json'),dict(sha256=b.sha(path)))
def main():
 p=b.verify();torch.set_num_threads(1);pool=[];checks=[];owner=b.module('v76_owner',b.ROOT/'recovery_failure_audit_v43/labels.py').owner
 for e in p['full_inputs']:
  seq=e['sequence'];end=p['train_boundaries'][seq];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,e['info']['validation_frames']+1)}
  def identity(f,box):
   rows=gg[f];valid=(rows[:,6]!=0)&(rows[:,7]==1);boxes=rows[valid,2:6].copy();boxes[:,2:]+=boxes[:,:2];ov=iou_matrix([box],boxes)[0];plausible=rows[valid,1][ov>=.5].astype(int).tolist();a=np.asarray(box);inter=np.maximum(np.minimum(a[2:],boxes[:,2:])-np.maximum(a[:2],boxes[:,:2]),0).prod(1);inside=(((boxes[:,:2]+boxes[:,2:])/2>a[:2])&((boxes[:,:2]+boxes[:,2:])/2<a[2:])).all(1);mixed=inside&(inter/max(float(np.maximum(a[2:]-a[:2],0).prod()),1e-9)>=.2);return dict(owner=owner(box,rows),ambiguous=len(plausible)>1 or int(mixed.sum())>1,plausible=plausible)
  for seed in p['seeds']:
   ce=next(r for r in p['cached_E4'] if r['sequence']==seq and r['seed']==seed)
   assert b.sha(ce['path'])==ce['sha256']
   with np.load(ce['path']) as zz:z={k:zz[k] for k in zz.files}
   m,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(m);old,_=load(b.c.OUT/'models'/f's{seed}'/'best.pt');t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[]
   def collect(tt,pred,d,v,ut,ud,out):
    rr=propose(tt,pred,d,v,ut,ud,out,fn);pairs=choose(old,rr,anti=True)
    for r in rr:
     tr=next(tr for tr in tt.tracks if tr.id==r['track_id']);when=tt.gallery[tr.id][2];gh=next(h for h in tr.history if h[0]==when);recent=tr.history[-2:] if tr.confirmed else tr.history[-1:];ids=[identity(ff,box) for ff,box,sc in recent]+[identity(when,gh[1])];dest=identity(tt.frame,d[r['det_index'],:4]);source=ids[0]['owner'] if all(x['owner'] is not None and x['owner']==ids[0]['owner'] for x in ids) else None
     pool.append(dict(**r,seed=seed,sequence=seq,frame=tt.frame,phase='train' if tt.frame<=end else 'selection',source_GT=source,target_GT=dest['owner'],ambiguity=dest['ambiguous'] or any(x['ambiguous'] for x in ids),source_plausible=ids[-1]['plausible'],target_plausible=dest['plausible'],original_chosen=(r['track_id'],r['det_index']) in pairs,history_frames=[ff for ff,box,sc in recent]))
    return pairs
   t.late_policy=collect
   for f in range(1,e['info']['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);t.events=[]
   for phase,a,bb in [('train',1,end),('selection',end+1,e['info']['validation_frames'])]:export(b.OUT/'baseline'/phase/f's{seed}'/'data'/f'{seq}.txt',[[int(r[0])-a+1,*r[1:]] for r in rows if a<=r[0]<=bb])
   checks.append(dict(seed=seed,sequence=seq,frames=e['info']['validation_frames'],phase_boundary=end,GT_only_logging=True));print('COLLECTED',seed,seq,len(pool),flush=True)
 with (b.OUT/'pool.pkl').open('wb') as h:pickle.dump(pool,h,protocol=5)
 b.save(b.OUT/'collection_checks.json',checks);b.save(b.OUT/'pool_lock.json',dict(sha256=b.sha(b.OUT/'pool.pkl')));b.verify()
if __name__=='__main__':main()

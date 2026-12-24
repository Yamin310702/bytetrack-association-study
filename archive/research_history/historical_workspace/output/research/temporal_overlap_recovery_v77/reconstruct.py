import boot as b
import torch,numpy as np,pickle,collections
from fusion import load as loadbase,scorer
from model import load,choose
from tracker import Tracker
from proposals import propose,NAMES
import context_features as ctx
def main():
 p=b.verify();b.numpy_compat();torch.set_num_threads(1);examples=pickle.load((b.V76/'results/examples.pkl').open('rb'));output={};checks=[]
 for e in p['full_inputs']:
  seq=e['sequence']
  for seed in p['seeds']:
   ce=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==seq);assert b.sha(ce['path'])==ce['sha256']
   with np.load(ce['path']) as zz:z={k:zz[k] for k in zz.files}
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(base);old,_=load(b.c.OUT/'models'/f's{seed}'/'best.pt')
   for mode in ['V71','V74']:
    cases=[r for r in examples if r['seed']==seed and r['sequence']==seq and (r['case'].startswith('n'))==(mode=='V74')];lookup=collections.defaultdict(list)
    for r in cases:lookup[r['frame']].append(r)
    t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.context_memory={};rows=[]
    def callback(tt,pred,d,v,ut,ud,out):
     rr=propose(tt,pred,d,v,ut,ud,out,fn);ix={(r['track_id'],r['det_index']):r for r in rr}
     for case in lookup.get(tt.frame,[]):
      r=ix[(case['track_id'],case['det_index'])];assert np.array_equal(r['features'],case['features']),(case['case'],'original30feature mismatch');extra=ctx.make(tt,pred,d,v,r['track_id'],r['det_index']);output[case['case']]={**case,'original_features':case['features'].copy(),'features':np.r_[case['features'],extra].astype(np.float32)};assert case['case'] in output
     return choose(old,rr,anti=True) if mode=='V74' else []
    t.late_policy=callback
    for f in range(1,e['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(d,v)]);ctx.remember(t,d,v);t.events=[]
    if mode=='V74':
     for phase,start,end in [('train',1,p['train_boundaries'][seq]),('selection',p['train_boundaries'][seq]+1,e['info']['validation_frames'])]:
      a=np.asarray([[int(r[0])-start+1,*r[1:]] for r in rows if start<=r[0]<=end]);ref=np.loadtxt(b.V76/'results/baseline'/phase/f's{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
    else:
     ref=np.loadtxt(b.ROOT/'learned_safe_recovery_v73/results/label_tracking/train/MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);a=np.asarray([r for r in rows if r[0]<=p['train_boundaries'][seq]]);assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
    assert all(r['case'] in output for r in cases);checks.append(dict(seed=seed,sequence=seq,mode=mode,frames=e['info']['validation_frames'],contexts=len(cases),original30_exact=True,baseline_trajectory_exact=True));print('RECONSTRUCTED',seed,seq,mode,len(cases),flush=True)
 assert len(output)==len(examples)==861;augmented=[output[r['case']] for r in examples]
 with (b.OUT/'examples.pkl').open('wb') as h:pickle.dump(augmented,h,protocol=5)
 b.save(b.OUT/'feature_lock.json',dict(sha256=b.sha(b.OUT/'examples.pkl'),parent_sha256=b.sha(b.V76/'results/examples.pkl')));b.save(b.OUT/'reconstruction_checks.json',checks);b.save(b.OUT/'feature_names.json',dict(original=NAMES,temporal=ctx.TEMPORAL_NAMES,overlap=ctx.OVERLAP_NAMES,all=NAMES+ctx.NAMES));b.verify()
if __name__=='__main__':main()

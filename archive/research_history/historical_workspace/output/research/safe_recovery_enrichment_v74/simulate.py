import common as c
import torch,numpy as np,json,pickle,csv,copy,argparse
from fusion import load,scorer
from tracker import Tracker
def export(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
 c.save(path.with_suffix('.json'),dict(sha256=c.sha(path)))
def main(seed):
 p=c.verify();torch.set_num_threads(1);assert c.sha(c.OUT/'extra_examples.pkl')==json.loads((c.OUT/'examples_lock.json').read_text())['sha256']
 with (c.OUT/'extra_examples.pkl').open('rb') as h:examples=pickle.load(h)
 m,_=load(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(m);checks=[]
 for e in p['full_inputs']:
  seq=e['sequence'];entry=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==seq)
  with np.load(entry['path']) as zz:z={k:zz[k] for k in zz.files}
  cases=[r for r in examples if r['seed']==seed and r['sequence']==seq];t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');prefix=[];controls=set()
  for f in range(1,p['train_boundaries'][seq]+1):
   for case in [r for r in cases if r['frame']==f]:
    phase=case['phase'];start,end=(1,p['train_boundaries'][seq]) if phase=='train' else (p['train_boundaries'][seq]+1,e['info']['validation_frames']);before=copy.deepcopy(t);before.events=[];applied=[]
    def force(tt,pred,d,v,ut,ud,out):
     if tt.frame!=case['frame']:return []
     assert case['track_id'] not in ut and case['det_index'] not in ud;applied.append(tt.frame);return [(case['track_id'],case['det_index'])]
    before.late_policy=force;rows=list(prefix)
    for g in range(f,end+1):
     lo,hi=z['offsets'][g-1:g+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in before.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);before.events=[]
    assert applied==[f];output=[[int(r[0])-start+1,*r[1:]] for r in rows if start<=r[0]<=end];assert all(1<=r[0]<=end-start+1 for r in output);export(c.OUT/'label_tracking'/phase/'MOT17/trackers'/case['case']/'data'/f'{seq}.txt',output);checks.append(dict(case=case['case'],phase=phase,seed=seed,sequence=seq,intervention_frame=f,last_simulated_frame=end,no_training_suffix_leak=phase!='train' or end==p['train_boundaries'][seq],applied_once=True))
    # One no-op snapshot/event-pruning replay per phase checks this speed optimization.
    if phase not in controls:
     cc=copy.deepcopy(t);cc.events=[];rr=list(prefix)
     for g in range(f,end+1):
      lo,hi=z['offsets'][g-1:g+1];rr.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in cc.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);cc.events=[]
     actual=np.array([[int(r[0])-start+1,*r[1:]] for r in rr if start<=r[0]<=end]);reference=np.loadtxt(c.OUT/'label_tracking'/phase/'MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert actual.shape==reference.shape and actual.tobytes()==reference.tobytes();controls.add(phase)
    if len(checks)%10==0:print('LABEL SIMULATION',seed,len(checks),flush=True)
   lo,hi=z['offsets'][f-1:f+1];prefix.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);t.events=[]
  print('SCENE SIMULATED',seed,seq,flush=True)
 c.save(c.OUT/f'simulation_s{seed}.json',dict(checks=checks,snapshot_noop_prefix_controls_exact=True));c.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)

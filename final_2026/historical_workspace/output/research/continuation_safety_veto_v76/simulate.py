import boot as b
import torch,numpy as np,pickle,copy,argparse
from fusion import load as loadbase,scorer
from model import load
from tracker import Tracker
from policy import policy
from collect import export
def main(seed):
 p=b.verify();torch.set_num_threads(1);cases=pickle.load((b.OUT/'extra.pkl').open('rb'));assert b.sha(b.OUT/'extra.pkl')==__import__('json').loads((b.OUT/'selection_lock.json').read_text())['sha256'];base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(base);old,_=load(b.c.OUT/'models'/f's{seed}'/'best.pt');normal=policy(fn,old);checks=[]
 for e in p['full_inputs']:
  seq=e['sequence'];boundary=p['train_boundaries'][seq];ce=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==seq)
  with np.load(ce['path']) as zz:z={k:zz[k] for k in zz.files}
  todo=[r for r in cases if r['seed']==seed and r['sequence']==seq and r['category'] in ['clean','unknown']];t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.late_policy=normal;prefix=[];controls=set()
  for f in range(1,e['info']['validation_frames']+1):
   for case in [r for r in todo if r['frame']==f]:
    first,last=(1,boundary) if case['phase']=='train' else (boundary+1,e['info']['validation_frames'])
    for arm in ['accept','defer']:
     tt=copy.deepcopy(t);tt.events=[];applied=[];rows=list(prefix)
     def intervention(t0,pred,d,v,ut,ud,out):
      if t0.frame!=f:return normal(t0,pred,d,v,ut,ud,out)
      assert case['track_id'] not in ut and case['det_index'] not in ud;applied.append(t0.frame);return [(case['track_id'],case['det_index'])] if arm=='accept' else []
     tt.late_policy=intervention
     for g in range(f,last+1):
      lo,hi=z['offsets'][g-1:g+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in tt.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);tt.events=[]
     assert applied==[f];export(b.OUT/'counterfactual'/case['phase']/(case['case']+'_'+arm)/'data'/f'{seq}.txt',[[int(r[0])-first+1,*r[1:]] for r in rows if first<=r[0]<=last])
    if case['phase'] not in controls:
     tt=copy.deepcopy(t);tt.events=[];rows=list(prefix)
     for g in range(f,last+1):
      lo,hi=z['offsets'][g-1:g+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in tt.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);tt.events=[]
     actual=np.asarray([[int(r[0])-first+1,*r[1:]] for r in rows if first<=r[0]<=last]);ref=np.loadtxt(b.OUT/'baseline'/case['phase']/f's{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert actual.shape==ref.shape and actual.tobytes()==ref.tobytes();controls.add(case['phase'])
    checks.append(dict(case=case['case'],phase=case['phase'],frame=f,last_simulated_frame=last,training_stops_at_boundary=case['phase']!='train' or last==boundary,applied_once_each_arm=True));print('PAIRED',seed,seq,case['case'],f,last,flush=True)
   lo,hi=z['offsets'][f-1:f+1];prefix.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])]);t.events=[]
  print('SIMULATED SCENE',seed,seq,flush=True)
 b.save(b.OUT/f'simulation_s{seed}.json',dict(checks=checks,snapshot_controls_exact=True));b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)

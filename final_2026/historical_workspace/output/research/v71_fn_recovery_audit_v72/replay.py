from boot import c,OUT,METHOD,ROOT,HERE
import torch,numpy as np,json,csv,argparse
from fusion import load,scorer
def main(seed):
 p=c.verify();torch.set_num_threads(1);T=c.module('v72_late_recovery',HERE/'late_tracker.py').Tracker;cases=json.loads((OUT/'candidate_plan.json').read_text())['cases'];m,_=load(c.OUT/'models'/METHOD/f's{seed}'/'best.pt');fn=scorer(m);checks=[]
 for e in [r for r in p['inputs'] if r['seed']==seed]:
  seq=e['sequence'];info=e['info']
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  archive=np.loadtxt(c.OUT/'tracking/validation_development_half/MOT17/trackers'/f'{METHOD}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2)
  local=[r for r in cases if r['seed']==seed and r['sequence']==seq]+[dict(case=f'control_s{seed}_{seq}',seed=seed,sequence=seq,frame=None)]
  for case in local:
   t=T(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.late_request=case if case['frame'] is not None else None;t.late_applied=[];rows=[]
   for f in range(1,info['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];out=t.update(z['boxes'][lo:hi],z['reid'][lo:hi]);assert len({r[1] for r in out})==len(out);rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
   actual=np.asarray(rows);cut=case['frame'];a=archive if cut is None else archive[archive[:,0]<cut];b=actual if cut is None else actual[actual[:,0]<cut];assert a.shape==b.shape and a.tobytes()==b.tobytes();assert len(t.late_applied)==(1 if cut is not None else 0)
   path=OUT/'diagnostic_tracking'/case['case']/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),case=case,applied=t.late_applied,GT_selected_oracle_diagnostic=True,GT_runtime=False));checks.append(dict(case=case['case'],prefix_archive_exact=True,applied=len(t.late_applied),control_archive_exact=cut is None));print('REPLAY',case['case'],flush=True)
 c.save(OUT/f'diagnostic_checks_s{seed}.json',checks);c.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)

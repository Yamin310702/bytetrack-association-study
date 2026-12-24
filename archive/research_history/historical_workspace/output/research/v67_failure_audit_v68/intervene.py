"""Post-hoc causal diagnostics, NOT candidates for model/threshold selection.
Use baseline scores at a specified frame, then resume frozen adaptive scores.
No GT-conditioned runtime decisions; all other frames/settings stay unchanged.
"""
import boot
from boot import c,OUT
import torch,numpy as np,json,csv
from network import load as load_base,scorer as base_scorer
from fusion import load as load_fusion,scorer

def main():
 p=c.verify();torch.set_num_threads(1);seed=20261202
 T=c.module('v68_intervention_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker
 b,_=load_base(next(r['path'] for r in p['models'] if r['seed']==seed and r['method']=='E4_baseline'));a,_=load_fusion(next(r['path'] for r in p['models'] if r['seed']==seed and r['method']=='adaptive_original_IoU'));bf=base_scorer(b);af=scorer(a)
 cases={'dancetrack0015':{'adaptive_control':[], 'base_at_363':[363], 'base_at_380':[380], 'base_at_363_380':[363,380]},'dancetrack0012':{'adaptive_control':[], 'base_at_458':[458], 'base_at_476':[476], 'base_at_458_476':[458,476]}}
 c.save(OUT/'intervention_plan.json',dict(posthoc_diagnostic_only=True,no_frozen_V67_results_replaced=True,seed=seed,cases=cases))
 checks=[]
 for seq,arms in cases.items():
  with np.load(c.OUT/'cache'/f's{seed}'/f'{seq}.npz') as zz:z={k:zz[k] for k in zz.files}
  for name,frames in arms.items():
   t=T(20,'Learned',af,max_low_gap=4,gate_mode='baseline');rows=[]
   for f in range(1,len(z['offsets'])):
    t.scorer=bf if f in frames else af;lo,hi=z['offsets'][f-1:f+1]
    rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])])
   path=OUT/'diagnostic_tracking'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),frames_using_baseline_scores=frames,GT_runtime=False,posthoc_not_independent_test=True))
   archive=np.loadtxt(c.OUT/'tracking/external/MOT17/trackers'/f'adaptive_original_IoU_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);out=np.asarray(rows);before=archive[archive[:,0]<min(frames)] if frames else archive;observed=out[out[:,0]<min(frames)] if frames else out;assert before.shape==observed.shape and before.tobytes()==observed.tobytes()
   checks.append(dict(sequence=seq,arm=name,pre_intervention_output_exact=True,control_archive_exact=not frames));print('DIAGNOSTIC',seq,name,flush=True)
 c.save(OUT/'intervention_checks.json',checks);c.verify()
if __name__=='__main__':main()

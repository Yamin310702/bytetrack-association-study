"""Requested seed1 intervention, separate from the frozen primary-seed diagnostic.

The registered primary_seed is seed3, not seed1; the original audit used that
field for its intervention. Factual score/decoder replays are unaffected.
"""
import common136 as c
import json,csv,numpy as np,torch
from model135 import load
from model129 import Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
def main():
 p=c.verify();seed=p['seeds'][0];assert seed==20261201;seq='MOT17-11-FRCNN';assert seq in p['scenes'];torch.set_num_threads(1)
 base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==seq));m,_=load(next(r['path'] for r in p['trained_models'] if r['seed']==seed and r['scene']==seq and r['mode']=='split_targets'));ad=Adapter(base,m,1.);dec=Decoder({seed:ad},{seed:p['biases'][str(seed)]});out=[];injected=False
 for fr in c.data.records(seq):
  f=fr['frame']
  if f>p['train_end'][seq]:break
  ad.bind(fr['extended'])
  if f==62:
   al=dec.aliases[seed];assert 17 not in al and 17 not in al.values() and 6 not in al and 6 not in al.values();assert 6 not in {int(r[1]) for r in fr['outputs']};assert any(q['new_ID']==17 and any(x['old_ID']==6 and x['allowed'] for x in q['candidates']) for q in fr['extended']);al[17]=6;injected=True
  out.extend(export(dec.apply(f,fr['outputs'],fr['extended'])[seed]))
 assert injected;arr=np.array(out);V129=np.loadtxt(c.parent.parent.OUT/'tracking/train/MOT17/trackers'/f'V129_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);split=np.loadtxt(c.parent.OUT/'tracking/train/MOT17/trackers'/f'split_targets_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);r=dict(scene=seq,seed=seed,registered_primary_seed=p['primary_seed'],requested_seed1=True,frame=62,new_ID=17,old_ID=6,reference_equal_entire_prefix=bool(np.array_equal(arr,V129)),original_split_equal=bool(np.array_equal(arr,split)),changed_ID_rows_vs_split=int((arr[:,1]!=split[:,1]).sum()),rows=len(arr),offline_reference_action_only=True,not_a_deployable_solution=True)
 with (c.OUT/'counterfactual_only/reference_action_f62_seed1.csv').open('w',newline='') as h:csv.writer(h).writerows(out)
 c.save(c.OUT/'f62_seed1_reference_intervention.json',r);c.save(c.OUT/'intervention_seed_correction.json',dict(initial_intervention_used_registered_primary_seed=p['primary_seed'],requested_seed1=seed,factual_replays_unchanged=True,corrected_separate_diagnostic=True,script_sha256=c.sha(__file__)));print(r)
if __name__=='__main__':main()

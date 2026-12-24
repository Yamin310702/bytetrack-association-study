import pipeline as p
import json,numpy as np,csv
from pathlib import Path
from scipy.optimize import linear_sum_assignment

def iou(a,b):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4);inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(-1);union=np.maximum(a[:,2:]-a[:,:2],0).prod(-1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(-1)[None,:]-inter;return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def main():
 plan=p.verify();ready=json.loads((p.OUT/'readiness.json').read_text());rows=[];aliases=[]
 for s in ready['sequences']:
  seq=s['sequence'];gt=np.loadtxt(Path(plan['data_root'])/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2);zz=np.load(p.OUT/'cache'/f'{seq}.npz');z={k:zz[k] for k in zz.files};total=hits=boxes=0
  for f in range(1,s['frames']+1):
   g=gt[gt[:,0]==f,2:6].copy();g[:,2:]+=g[:,:2];lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi,:4];ov=iou(g,d);nr,nc=ov.shape;allowed=ov>=.5;cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-(min(nr,nc)+1+ov),0);a,b=linear_sum_assignment(cost);hits+=sum(j<nc and allowed[i,j] for i,j in zip(a,b));total+=len(g);boxes+=len(d)
  rows.append(dict(sequence=seq,GT_boxes=int(total),cached_boxes=int(boxes),oracle_geometric_matches=int(hits),coverage_pct=100*hits/total,not_semantic_identity_or_detection_AP=True))
  for seed in [20261201,20261202,20261203]:
   base=p.OUT/'tracking/external/MOT17/trackers'/f'V52_calibration_s{seed}'/'data'/f'{seq}.txt'
   for name in ['V54_unconstrained','V54_retention']:
    target=p.OUT/'tracking/external/MOT17/trackers'/f'{name}_s{seed}'/'data'/f'{seq}.txt';exact=base.read_bytes()==target.read_bytes();assert exact,'Tensor-identical selected models should preserve outputs';aliases.append(dict(sequence=seq,seed=seed,method=name,byte_exact_V52=True))
 rows.append(dict(sequence='COMBINED_SEQ',GT_boxes=sum(r['GT_boxes'] for r in rows),cached_boxes=sum(r['cached_boxes'] for r in rows),oracle_geometric_matches=sum(r['oracle_geometric_matches'] for r in rows),coverage_pct=100*sum(r['oracle_geometric_matches'] for r in rows)/sum(r['GT_boxes'] for r in rows),not_semantic_identity_or_detection_AP=True))
 for name,data in [('geometric_coverage',rows),('selected_model_alias_checks',aliases)]:
  with (p.OUT/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 p.save(p.OUT/'diagnostic_checks.json',dict(all18selected_alias_outputs_byte_exact=True,oracle_is_max_cardinality_one_to_one_IoU05=True,no_training_or_selection_on_new_data=True));print('DIAGNOSTICS COMPLETE',rows[-1],flush=True)
if __name__=='__main__':main()

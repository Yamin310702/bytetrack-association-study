from pathlib import Path
import json,csv,numpy as np,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;read=lambda p:list(csv.DictReader(p.open()));plan=json.loads((ROOT/'appearance_memory_v84/results/plan.json').read_text());parent=json.loads((ROOT/'safe_recovery_enrichment_v74/results/plan.json').read_text());spec=importlib.util.spec_from_file_location('own85',ROOT/'recovery_failure_audit_v43/labels.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def iou(a,b):
 wh=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0);inter=wh.prod();return float(inter/max((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter,1e-12))
rows=[]
for r in read(H/'handoff/first_handoffs_enriched.csv'):
 seq=r['scene'];f=int(r['frame']);inp=next(e for e in parent['full_inputs'] if e['sequence']==seq);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]==f];z=np.load(next(e['path'] for e in plan['inputs'] if e['scene']==seq));lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];pred=np.array([float(x) for x in r['pred_box'].split(';')]);correct=[k for k,b in enumerate(d) if m.owner(b[:4],gt)==int(r['GT'])];high=[k for k in correct if d[k,4]>=.6];low=[k for k in correct if d[k,4]<.6];row=dict(scene=seq,frame=f,intended_GT=r['GT'],first_handoff_stage=r['stage'],global_unique_correct=len(correct),correct_high=len(high),correct_low=len(low),correct_high_gate_pass=sum(iou(pred,d[k,:4])>=.3 for k in high),correct_low_gate_pass=sum(iou(pred,d[k,:4])>=.5 for k in low),best_correct_prediction_IoU=max((iou(pred,d[k,:4]) for k in correct),default=None));rows.append(row)
with (H/'handoff/global_candidates.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows)

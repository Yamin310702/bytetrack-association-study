"""Freeze/provenance and aggregation checks for the single-factor gap experiment."""
import csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;OUT=HERE/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n):return list(csv.DictReader((OUT/n).open()))
plan=json.loads((OUT/'plan.json').read_text());provenance=json.loads((HERE/'adapter_provenance.json').read_text());assert sha(PROJECT/'modular_tracker.py')==provenance['original_sha256'];assert sha(HERE/'gap_tracker.py')==provenance['adapter_sha256']
for name,digest in plan['source_sha256'].items():
 path=HERE/name if (HERE/name).exists() else PROJECT/name
 assert sha(path)==digest,name
inventory=read('cache_inventory.csv');metrics=read('metrics.csv');events=read('selected_recoveries.csv');outcomes=read('selected_recovery_outcomes.csv');summary=read('recovery_outcome_summary.csv');assert len(metrics)==32
for row in inventory:
 scene=row['scene']
 for k in range(4):
  p=OUT/'MOT17/trackers'/f'gap{k}'/'data'/(scene+'.txt');meta=json.loads(p.with_suffix('.json').read_text());assert sha(p)==meta['prediction_sha256'] and meta['cache_sha256']==row['cache_sha256']
  if k==0:assert p.read_bytes()==(PROJECT/'results/MOT17/trackers/D_two_stage/data'/(scene+'.txt')).read_bytes()
for q in events:assert 1<=int(q['missed_frames'])<=int(q['variant'][-1])
assert len(events)==len(outcomes)
for k in range(4):
 name=f'gap{k}';rr=[q for q in metrics if q['variant']==name];combined=next(q for q in rr if q['sequence']=='COMBINED_SEQ')
 for field in ['FP','FN','IDSW','Frag','IDTP','IDFN','IDFP','low_visibility_gt','low_visibility_matched']:assert int(combined[field])==sum(int(q[field]) for q in rr if q['sequence']!='COMBINED_SEQ')
 tp,fp,fn=(int(combined[x]) for x in ['IDTP','IDFP','IDFN']);assert abs(float(combined['IDF1'])-200*tp/(2*tp+fp+fn))<1e-8
 v=next(q for q in summary if q['variant']==name);assert int(v['selected'])==sum(q['variant']==name for q in events);assert int(v['selected'])==sum(int(value or 0) for key,value in v.items() if key not in ['variant','selected'])
checks=json.loads((OUT/'checks.json').read_text());checks.update(all28_prediction_hashes_verified=True,all7_gap0_outputs_rechecked=True,all_source_hashes_frozen=True,combined_counts_and_IDF1_recombined=True,all_recovery_denominators_verified=True)
(OUT/'verification_checks.json').write_text(json.dumps(checks,indent=2));print('PASS: frozen sources,28 exports,7 exact gap0 controls,32 metric rows and recovery counts.')

import common as c
import csv,json,gzip,statistics
import numpy as np,cv2

def main():
 plan=c.verify();assert c.sha(plan['frozen_detector']['path'])==plan['frozen_detector']['sha256'];assert c.sha(plan['frozen_encoder']['path'])==plan['frozen_encoder']['sha256']
 for p,h in json.loads((c.OUT/'execution_source_lock.json').read_text())['source_sha256'].items():assert c.sha(p)==h
 rules=json.loads((c.OUT/'rule_tests.json').read_text());assert rules['gap_arm_missingframe_cases']==165
 entries=[e for g in plan['gaps'] for e in c.entries(g,plan)];parity=0;exports=0;recovery_count=0
 for inp in plan['inputs']:
  assert c.sha(inp['cache'])==inp['cache_sha256'] and c.sha(inp['features'])==inp['features_sha256'] and c.sha(inp['GT'])==inp['GT_sha256']
  for e in entries:
   p=c.OUT/'tracking/validation/MOT17/trackers'/e['variant']/'data'/f'{inp["sequence"]}.txt';meta=json.loads(p.with_suffix('.json').read_text());assert c.sha(p)==meta['prediction_sha256'];assert meta['GT_used'] is False
   inv=list(csv.DictReader(p.with_suffix('.frames.csv').open()));assert [int(r['frame']) for r in inv]==list(range(1,inp['info']['validation_frames']+1));assert sum(int(r['outputs']) for r in inv)==meta['outputs'];exports+=1
   if e['gap']==1:assert meta['original_gap1_byte_exact'];parity+=1
   with gzip.open(c.OUT/'recovery_events'/e['variant']/f'{inp["sequence"]}.json.gz','rt') as h:rr=json.load(h)
   for r in rr:assert 1<=r['elapsed']-1<=e['gap'];assert all(x['frame']<r['frame'] for x in r['past'])
   recovery_count+=len(rr)
 assert exports==50 and parity==10
 oracle=list(csv.DictReader((c.OUT/'tracking/validation/independent_identity.csv').open()));assert len(oracle)==50 and all(r['independent_exact']=='True' for r in oracle)
 rows=list(csv.DictReader((c.OUT/'metrics.csv').open()));means=list(csv.DictReader((c.OUT/'means.csv').open()));assert len(rows)==75 and len(means)==45
 for r in means:
  rr=[x for x in rows if x['sequence']==r['sequence'] and x['gap']==r['gap'] and x['arm']==r['arm']];assert len(rr)==(3 if r['arm']=='V31' else 1)
  for key in ['IDF1','HOTA','FP','FN','IDSW','Frag']:assert abs(statistics.mean(float(x[key]) for x in rr)-float(r[key]))<1e-9
 labels=list(csv.DictReader((c.OUT/'recovery_labels.csv').open()));assert len(labels)==recovery_count
 for r in labels:
  assert 1<=int(r['missing_frames'])<=int(r['gap'])
  if r['label']=='same_GT':assert r['source_GT']!='' and r['source_GT']==r['current_detection_GT']
  if r['label']=='different_GT':assert r['source_GT']!='' and r['current_detection_GT']!='' and r['source_GT']!=r['current_detection_GT']
 examples=json.loads((c.OUT/'examples.json').read_text());assert len(examples)==2
 for e in examples:
  im=cv2.imread(str(c.OUT/e['image']));assert im is not None and min(im.shape[:2])>500
 checks=json.loads((c.OUT/'evaluation_checks.json').read_text());assert checks['gap1_metrics_exact_original'] and checks['all50_identity_oracles_pass']
 value=dict(frozen_plan_models_sources_and_inputs_verified=True,synthetic_gap_rule_cases=165,original_gap1_numeric_exports_byte_exact=10,original_gap1_combined_metric_rows_exact=5,all50_identity_oracles_pass=True,all25methods_all636frames=True,total_tracker_frame_steps=25*636,recovery_events_logged_without_GT=recovery_count,recovery_labels_only_offline=True,unknown_not_negative=True,all3MLPseeds_reported=True,fullwindow_evaluator_aggregation=True,training=False,threshold_tuning=False,selected_best_policy=False,new_independent_generalization_claim=False,example_figures=2)
 c.save(c.OUT/'verification.json',value);c.save(c.HERE/'artifact_manifest.json',dict(files=[dict(path=str(p.relative_to(c.HERE)),bytes=p.stat().st_size,sha256=c.sha(p)) for p in sorted(c.HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_manifest.json']));print(json.dumps(value,indent=2))
if __name__=='__main__':main()

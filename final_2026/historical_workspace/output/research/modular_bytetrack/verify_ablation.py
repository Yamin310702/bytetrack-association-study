"""Validate emitted cache ablation metrics and that core algorithms use own modules."""
import ast,csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'neural_recovery_reid'));import reid_runtime as context
c=context.c
split=json.loads((c.ARCHIVE/'split_info.json').read_text());rows=list(csv.DictReader((OUT/'metrics.csv').open()));methods=list(json.loads((OUT/'plan.json').read_text())['variants'])
for name in ['kalman.py','assignment.py','modular_tracker.py']:
 tree=ast.parse((HERE/name).read_text())
 for node in ast.walk(tree):
  if isinstance(node,ast.Import):assert all(x.name.split('.')[0] in ['numpy'] for x in node.names)
  if isinstance(node,ast.ImportFrom):assert node.module in ['dataclasses','kalman','assignment']
cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg)
checked=0
for scene in split:
 for method in methods:
  data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');res=metrics[0].eval_sequence(data);q=next(q for q in rows if q['sequence']==scene and q['variant']==method)
  assert abs(float(q['MOTA'])-100*res['MOTA'])<1e-8
  path=OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');meta=json.loads(path.with_suffix('.json').read_text());assert c.m.study.sha256(path)==meta['prediction_sha256'];cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz');assert c.m.study.sha256(cache)==meta['cache_sha256'];checked+=1
  for k,key in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW'),('Frag','Frag')]:assert int(q[k])==int(res[key])
checks=json.loads((OUT/'ablation_checks.json').read_text());checks.update(all28_clear_MOTA_and_count_rows_reverified=True,all28_prediction_and_cache_hashes_verified=True,core_AST_no_external_tracking_filter_or_assignment_calls=True)
(OUT/'ablation_verification.json').write_text(json.dumps(checks,indent=2));print('PASS',checked,'scene/variant rows and pure own-module imports.');c.m.verify_frozen_sources()

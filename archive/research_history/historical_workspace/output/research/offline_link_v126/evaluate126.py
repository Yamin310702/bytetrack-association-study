import common126 as c
import json,csv
p=c.verify();done=json.loads((c.OUT/'forward_complete.json').read_text())
for r in done['files']:assert c.sha(r['path'])==r['sha256']
assert not (c.OUT/'evaluation_started.json').exists();c.save(c.OUT/'evaluation_started.json',dict(predictions_locked_before_GT=True))
n=c.module('native126',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{'train':json.loads((c.OUT/'layout.json').read_text())}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;methods=json.loads((c.OUT/'methods.json').read_text());n.evaluate_tracking('train',methods,cls,metrics)
with (c.OUT/'tracking/train/metrics.csv').open() as h:rows=list(csv.DictReader(h))
with (c.ROOT/'memory_spacing_v119/results/tracking/train/metrics.csv').open() as h:prior=list(csv.DictReader(h))
count=0
for r in rows:
 if r['variant']!='V82' and not r['variant'].startswith('control_') and not r['variant'].startswith('noop_offline_'):continue
 name=r['variant'].replace('control_','V95_').replace('noop_offline_','V95_');old=next(q for q in prior if q['variant']==name and q['sequence']==r['sequence'])
 for k in r:
  if k not in ['variant','sequence']:assert float(r[k])==float(old[k]),(name,r['sequence'],k)
 count+=1
c.save(c.OUT/'evaluation_complete.json',dict(native_combined=True,independent_IDTP_checks=len(methods)*len(p['scenes']),archived_control_metric_rows_exact=count))

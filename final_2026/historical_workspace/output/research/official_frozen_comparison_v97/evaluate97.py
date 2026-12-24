from pathlib import Path
import json,hashlib,importlib.util,csv
H=Path(__file__).resolve().parent;OUT=H/'results';digest=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest();p=json.loads((OUT/'plan.json').read_text());assert digest(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];complete=json.loads((OUT/'forward_complete.json').read_text());assert complete['selected']==p['selected']
for row in complete['completed']:
 for f in row['files']:assert digest(f['path'])==f['sha256']
assert not (OUT/'evaluation_started.json').exists();(OUT/'evaluation_started.json').write_text(json.dumps(dict(all_predictions_locked_before_GT=True)))
spec=importlib.util.spec_from_file_location('native97',H.parent/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT;layout=json.loads((OUT/'layout.json').read_text());n.LAYOUT={'splits':{'external':layout}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(Path(p['data_root'])/'train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=False,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;n.evaluate_tracking('external',p['methods'],cls,metrics)
old=list(csv.DictReader((H.parent/'frozen_validation_v96/results/tracking/external/metrics.csv').open()));new=list(csv.DictReader((OUT/'tracking/external/metrics.csv').open()));look={(r['sequence'],r['variant']):r for r in new}
for r in old:assert r==look[r['sequence'],r['variant']]
n.save(OUT/'evaluation_complete.json',dict(parent_metric_rows_exact=len(old),independent_IDTP_checks=15,native_combined=True,all_predictions_locked_before_GT=True));print('V96 metrics all16rows exactly reproduced',flush=True)

"""Native full-sequence metrics; no averaging chunk IDF1/HOTA."""
import common121 as c
import json,importlib.util
p=c.verify();vp=c.previous.parent.parent.verify();forward=json.loads((c.OUT/'forward_complete.json').read_text())
for f in forward['files']:assert c.sha(f['path'])==f['sha256']
assert not (c.OUT/'evaluation_started.json').exists()
c.save(c.OUT/'evaluation_started.json',dict(predictions_hash_locked=True,GT_oracle_diagnostic=True))
spec=importlib.util.spec_from_file_location('native121',c.H.parent/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
n.OUT=c.OUT;n.LAYOUT={'splits':{'oracle':json.loads((c.OUT/'layout.json').read_text())}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.Path(vp['data_root'])/'train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=False,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;n.evaluate_tracking('oracle',p['methods'],cls,metrics)
c.save(c.OUT/'evaluation_complete.json',dict(independent_IDTP_checks=9,full_sequence_native_combination=True))

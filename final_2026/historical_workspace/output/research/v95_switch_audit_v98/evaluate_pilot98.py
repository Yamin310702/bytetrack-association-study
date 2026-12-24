from pathlib import Path
import json,hashlib,importlib.util
H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/'pilot_forward_complete.json').read_text())
for f in p['predictions']:assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
spec=importlib.util.spec_from_file_location('native98pilot',H.parent/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=P;n.LAYOUT={'splits':{'pilot':json.loads((P/'pilot_layout.json').read_text())}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(H.parent/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;n.evaluate_tracking('pilot',p['methods'],cls,metrics)

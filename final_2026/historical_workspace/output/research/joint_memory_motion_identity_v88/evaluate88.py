import common88 as a
import json
p=a.verify();n=a.module('v88_native',a.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=a.OUT;layout=json.loads((a.OUT/'layout.json').read_text());n.LAYOUT={'splits':{'validation':layout}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(a.ROOT/'learned_safe_recovery_v73/results/evaluation_GT/selection'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;n.evaluate_tracking('validation',json.loads((a.OUT/'methods.json').read_text()),cls,metrics);a.verify()

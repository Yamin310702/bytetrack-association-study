import bootstrap82 as b
import json

def main():
 b.verify();n=b.module('v82_native',b.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=b.OUT;layout=json.loads((b.OUT/'layout.json').read_text());n.LAYOUT={'splits':{'validation':layout}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(b.ROOT/'learned_safe_recovery_v73/results/evaluation_GT/selection'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking('validation',json.loads((b.OUT/'methods.json').read_text()),cls,metrics);b.verify()
if __name__=='__main__':main()

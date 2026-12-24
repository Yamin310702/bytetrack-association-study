import common as c
import json
def main():
 p=c.verify();n=c.module('v73_native_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{'validation_development_half':{r['sequence']:r['info'] for r in p['inputs']}}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking('validation_development_half',json.loads((c.OUT/'methods.json').read_text()),cls,metrics);print('EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()

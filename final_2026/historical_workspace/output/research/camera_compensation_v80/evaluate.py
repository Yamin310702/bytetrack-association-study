import boot as b
import json,argparse
def main(phase):
 b.verify();b.time_check();n=b.module('v80_native',b.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=b.OUT;layout=json.loads((b.OUT/f'layout_{phase}.json').read_text());n.LAYOUT={'splits':{phase:layout}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(b.V73/'results/evaluation_GT/selection' if phase=='validation' else b.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,json.loads((b.OUT/f'methods_{phase}.json').read_text()),cls,metrics);b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','comparison'],required=True);main(a.parse_args().phase)

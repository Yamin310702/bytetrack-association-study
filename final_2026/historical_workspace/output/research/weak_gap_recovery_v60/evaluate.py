import common as c
def main():
 p=c.prepare();phase='validation_development_half';entries=[e for e in p['inputs'] if e['seed']==p['seeds'][0]];methods=[f'{a}_s{s}' for s in p['seeds'] for a in p['arms']];n=c.module('v60_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{e['sequence']:e['info'] for e in entries}}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:i['validation_frames'] for s,i in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,methods,cls,metrics);print('EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()

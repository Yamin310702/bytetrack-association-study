import common as c
import json
def main():
 p=c.verify();seqs=json.loads((c.OUT/'readiness.json').read_text())['sequences'];n=c.module('v67_native_evaluation',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{'external':{s['sequence']:dict(validation_frames=s['frames']) for s in seqs}}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.DATA/'train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s['sequence']:s['frames'] for s in seqs});ds=cls(cfg)
  # Confirm native preprocessing retains every marked public DanceTrack GT row.
  for method in methods:
   for s in seqs:
    data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,s['sequence']),'pedestrian');assert data['num_gt_dets']==s['GT_rows']
  return ds
 n.dataset=dataset;n.evaluate_tracking('external',json.loads((c.OUT/'methods.json').read_text()),cls,metrics);c.save(c.OUT/'evaluation_checks.json',dict(methods=6,sequences=3,full_frames_each_method=sum(s['frames'] for s in seqs),all_GT_retained=True,training_on_new_sequences=False,checkpoint_or_threshold_selection_on_new_sequences=False));print('EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()

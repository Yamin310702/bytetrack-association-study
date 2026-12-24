import common91 as c,json,gzip
def main():
 p=c.verify();n=c.module('v91_native',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;layouts=json.loads((c.OUT/'layouts.json').read_text());n.LAYOUT={'splits':layouts};cls,metrics=n.modules();methods=json.loads((c.OUT/'methods.json').read_text());retained={}
 for phase in ['prefix','internal']:
  def dataset(cls,root,split,methods):
   cfg=cls.get_default_dataset_config();gt=c.OUT/'evaluation_GT/prefix' if phase=='prefix' else c.a.OUT/'evaluation_GT/internal';cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});base=cls(cfg)
   class Proxy:
    def get_raw_seq_data(self,method,scene):self.method=method;self.scene=scene;return base.get_raw_seq_data(method,scene)
    def get_preprocessed_seq_data(self,raw,klass):
     d=base.get_preprocessed_seq_data(raw,klass);retained[phase+'|'+self.method+'|'+self.scene]=dict(tracker_ids=[a.tolist() for a in d['original_tracker_ids']],gt_ids=[a.tolist() for a in d['original_gt_ids']]);return d
   return Proxy()
  n.dataset=dataset;n.evaluate_tracking(phase,methods,cls,metrics)
 with gzip.open(c.OUT/'preprocessing_retention.json.gz','wt') as fh:json.dump(retained,fh)
 c.verify();print('FN NATIVE EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()

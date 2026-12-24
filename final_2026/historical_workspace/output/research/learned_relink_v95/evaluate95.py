import common95 as c,json,argparse

def main(phase):
 p=c.verify();n=c.module('v95_native_'+phase,c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;layout=json.loads((c.OUT/f'{phase}_layout.json').read_text());n.LAYOUT={'splits':{phase:layout}};cls,metrics=n.modules();gt=c.ROOT/('extra_IDSW_audit_v94/results/evaluation_GT/train' if phase=='oof_train' else 'prior_protection_v90/results/evaluation_GT/internal')
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,json.loads((c.OUT/f'{phase}_methods.json').read_text()),cls,metrics);c.verify()
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof_train','internal'],required=True);main(q.parse_args().phase)

import bootstrap83 as c
import json,shutil

def main():
 p=c.verify();methods=json.loads((c.OUT/'official_methods.json').read_text());layout=json.loads((c.OUT/'layout.json').read_text())
 for arm in ['V71','frozen_motion','joint_detector','joint_motion']:
  method=f'{arm}_s{p["seed"]}';methods.append(method)
  for seq in p['scenes']:
   src=c.b.OUT/'tracking/validation/MOT17/trackers'/method/'data'/f'{seq}.txt';target=c.OUT/'tracking/validation/MOT17/trackers'/method/'data'/src.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target);c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),archive_source=str(src)))
 n=c.module('v83_native',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{'validation':layout}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'learned_safe_recovery_v73/results/evaluation_GT/selection'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking('validation',methods,cls,metrics);c.save(c.OUT/'methods.json',methods);c.verify()
if __name__=='__main__':main()

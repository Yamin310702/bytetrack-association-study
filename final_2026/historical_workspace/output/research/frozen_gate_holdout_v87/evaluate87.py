import common87 as a
import json,shutil
p=a.verify();assert (a.OUT/'forward_complete.json').exists();src=a.c.Path(p['data_root'])/'train'/p['selected'];gtroot=a.OUT/'GT';dest=gtroot/p['selected'];(dest/'gt').mkdir(parents=True,exist_ok=True);shutil.copyfile(src/'seqinfo.ini',dest/'seqinfo.ini');shutil.copyfile(src/'gt/gt.txt',dest/'gt/gt.txt');n=a.module('v87_native',a.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=a.OUT;layout=json.loads((a.OUT/'layout.json').read_text());n.LAYOUT={'splits':{'external':layout}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gtroot),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=False,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;n.evaluate_tracking('external',p['methods'],cls,metrics);a.verify()

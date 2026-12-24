"""Evaluation IO correction only: use already frozen 974-prefix GT, not full-video GT.
Original evaluator rejected out-of-range full GT frames before producing any metric.
No prediction, label, training, checkpoint, selection setting or original code changed.
"""
import common127 as c
import json,csv
def main():
 p=c.verify();lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 assert not (c.OUT/'train_evaluation_complete.json').exists()
 c.save(c.OUT/'evaluation_IO_correction.json',dict(reason='Full-video GT contains frames outside prefix evaluation lengths; TrackEval rejected before first metric. Use same frozen prefix GT as V125.',original_code_unchanged=True,predictions_unchanged=True,training_unchanged=True,settings_unchanged=True,script_sha256=c.sha(__file__)))
 n=c.data.module('native127prefix',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{'train':json.loads((c.OUT/'layout_train.json').read_text())}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((c.OUT/'methods.json').read_text());n.evaluate_tracking('train',methods,cls,metrics)
 old=list(csv.DictReader(open(c.reference.OUT/'tracking/train/metrics.csv')));new=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));count=0
 for r in new:
  arm,s=r['variant'].rsplit('_s',1)
  if arm not in ['V95','retention_2s','copy_init']:continue
  name=('control' if arm=='V95' else 'retention_2s_only')+'_s'+s;ref=next(z for z in old if z['variant']==name and z['sequence']==r['sequence'])
  for k in r:
   if k not in ['variant','sequence']:assert float(r[k])==float(ref[k]),(name,r['sequence'],k)
  count+=1
 c.save(c.OUT/'train_evaluation_complete.json',dict(methods=methods,native_combination=True,independent_IDTP_checks=63,archived_control_metric_rows_exact=count))
if __name__=='__main__':main()

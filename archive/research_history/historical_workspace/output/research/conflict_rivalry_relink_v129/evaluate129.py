from pathlib import Path
import json,csv,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main():
 spec=importlib.util.spec_from_file_location('native129',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT;p=json.loads((OUT/'plan.json').read_text());lock=json.loads((OUT/'prediction_lock.json').read_text())
 for r in lock['files']:assert n.digest(Path(r['path']))==r['sha256']
 assert not (OUT/'evaluation_complete.json').exists();n.save(OUT/'evaluation_started.json',dict(predictions_locked_before_GT=True));n.LAYOUT={'splits':{'train':json.loads((OUT/'layout.json').read_text())}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((OUT/'methods.json').read_text());n.evaluate_tracking('train',methods,cls,metrics);rr=list(csv.DictReader(open(OUT/'tracking/train/metrics.csv')));old=list(csv.DictReader(open(ROOT/'long_gap_finetune_v127/results/tracking/train/metrics.csv')));count=0
 for r in rr:
  arm,s=r['variant'].rsplit('_s',1)
  if arm not in ['V95','retention_2s','V127','zero']:continue
  name=('e030' if arm in ['V127','zero'] else arm)+'_s'+s;ref=next(z for z in old if z['variant']==name and z['sequence']==r['sequence'])
  for k in r:
   if k not in ['variant','sequence']:assert float(r[k])==float(ref[k])
  count+=1
 n.save(OUT/'evaluation_complete.json',dict(native_combined=True,independent_IDTP_checks=len(methods)*len(p['scenes']),control_metric_rows_exact=count))
if __name__=='__main__':main()

from pathlib import Path
import json,csv,importlib.util,sys
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main(phase):
 assert phase in ['train','full_train'];spec=importlib.util.spec_from_file_location('native140',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT;p=json.loads((OUT/'plan.json').read_text());lock=json.loads((OUT/'prediction_lock.json').read_text())
 for r in lock['files']+lock['models']:assert n.digest(Path(r['path']))==r['sha256']
 assert not (OUT/f'{phase}_evaluation_started.json').exists();n.save(OUT/f'{phase}_evaluation_started.json',dict(predictions_locked_before_GT=True));n.LAYOUT={'splits':json.loads((OUT/'layout.json').read_text())};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  gt=ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train' if phase=='train' else ROOT/'selective_guard_override_v139/results/evaluation_GT/full_train';cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((OUT/'methods.json').read_text());n.evaluate_tracking(phase,methods,cls,metrics);new=list(csv.DictReader(open(OUT/'tracking'/phase/'metrics.csv')));old=list(csv.DictReader(open(ROOT/'selective_guard_override_v139/results/tracking'/phase/'metrics.csv')));count=0
 for r in new:
  mode,s=r['variant'].rsplit('_s',1)
  if mode not in ['V129','V138','V139']:continue
  ref={'V129':'V129','V138':'V138','V139':'selective_override'}[mode];a=next(x for x in old if x['variant']==f'{ref}_s{s}' and x['sequence']==r['sequence'])
  for k in r:
   if k not in ['variant','sequence']:assert float(r[k])==float(a[k])
  count+=1
 n.save(OUT/f'{phase}_evaluation_complete.json',dict(reference_metric_rows_exact=count,independent_IDTP_checks=len(methods)*len(p['scenes']),native_full_sequence_combination=True))
if __name__=='__main__':main(sys.argv[1])

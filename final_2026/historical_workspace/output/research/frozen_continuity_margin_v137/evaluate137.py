from pathlib import Path
import json,csv,sys,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main(phase):
 assert phase in ['stage2','final'];spec=importlib.util.spec_from_file_location('native137',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT;p=json.loads((OUT/'plan.json').read_text());lock=json.loads((OUT/f'{phase}_prediction_lock.json').read_text())
 for r in lock['files']+lock['models']:assert n.digest(Path(r['path']))==r['sha256']
 assert not (OUT/f'{phase}_evaluation_started.json').exists();n.save(OUT/f'{phase}_evaluation_started.json',dict(predictions_models_locked_before_GT=True));n.LAYOUT={'splits':{phase:json.loads((OUT/f'{phase}_layout.json').read_text())}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((OUT/f'{phase}_methods.json').read_text());n.evaluate_tracking(phase,methods,cls,metrics);new=list(csv.DictReader(open(OUT/'tracking'/phase/'metrics.csv')));old=list(csv.DictReader(open(ROOT/'separate_identity_continuity_v135/results/tracking/train/metrics.csv')));oldstage=list(csv.DictReader(open(OUT/'tracking/stage2/metrics.csv'))) if phase=='final' else [];checks=0
 for r in new:
  mode,s=r['variant'].rsplit('_s',1)
  if mode in p['references']:a=next(x for x in old if x['variant']==f'{p["references"][mode]}_s{s}' and x['sequence']==r['sequence'])
  elif phase=='final' and mode=='frozen_person':a=next(x for x in oldstage if x['variant']==r['variant'] and x['sequence']==r['sequence'])
  else:continue
  for k in r:
   if k not in ['sequence','variant']:assert float(r[k])==float(a[k])
  checks+=1
 n.save(OUT/f'{phase}_evaluation_complete.json',dict(reference_metric_rows_exact=checks,independent_IDTP_checks=len(methods)*len(p['scenes']),native_complete_prefix_combination=True))
if __name__=='__main__':main(sys.argv[1])


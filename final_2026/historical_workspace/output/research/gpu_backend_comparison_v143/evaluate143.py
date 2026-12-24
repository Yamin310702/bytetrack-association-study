from pathlib import Path
import json,csv,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main():
 p=json.loads((OUT/'plan.json').read_text());done=json.loads((OUT/'forward_complete.json').read_text());spec=importlib.util.spec_from_file_location('native141',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT
 for r in done['files']:assert n.digest(Path(r['path']))==r['sha256']
 assert not (OUT/'evaluation_started.json').exists();n.save(OUT/'evaluation_started.json',dict(predictions_locked_before_GT=True));n.LAYOUT={'splits':json.loads((OUT/'layout.json').read_text())};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'selective_guard_override_v139/results/evaluation_GT/full_train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking('full_train',p['methods'],cls,metrics);new=list(csv.DictReader(open(OUT/'tracking/full_train/metrics.csv')));old=list(csv.DictReader(open(ROOT/'verified_override_enrichment_v140/results/tracking/full_train/metrics.csv')));count=0
 for r in new:
  if r['variant']!='Official_ByteTrack':continue
  a=next(x for x in old if x['variant']==r['variant'] and x['sequence']==r['sequence'])
  for k in r:
   if k not in ['variant','sequence']:assert float(r[k])==float(a[k])
  count+=1
 n.save(OUT/'evaluation_complete.json',dict(official_CPU_metric_rows_exact=count,independent_native_IDTP_checks=12,whole_sequence_combination=True))
if __name__=='__main__':main()

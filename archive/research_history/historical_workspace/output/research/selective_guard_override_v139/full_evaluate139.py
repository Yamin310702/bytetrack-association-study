"""Native full-length TRAIN03-video comparison; no tuning or model selection."""
from pathlib import Path
import json,csv,configparser,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main():
 spec=importlib.util.spec_from_file_location('native139full',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT;p=json.loads((OUT/'plan.json').read_text());q=json.loads((OUT/'full_evaluation_plan.json').read_text());assert n.digest(OUT/'full_evaluation_plan.json')==json.loads((OUT/'full_evaluation_plan_lock.json').read_text())['sha256'];lock=json.loads((OUT/'full_prediction_lock.json').read_text())
 for r in lock['files']+lock['trained_heads']+lock['source_models']:assert n.digest(Path(r['path']))==r['sha256']
 assert not (OUT/'full_evaluation_started.json').exists();n.save(OUT/'full_evaluation_started.json',dict(predictions_locked=True,training_data_only=True));manifest=[]
 for seq,N in q['full_frames'].items():
  source=next(r for r in p['GT'] if r['scene']==seq);assert n.digest(Path(source['path']))==source['sha256'];rows=[r for r in csv.reader(open(source['path'])) if int(float(r[0]))<=N];rows.sort(key=lambda r:(int(float(r[0])),int(float(r[1]))));dest=OUT/'evaluation_GT/full_train'/seq;(dest/'gt').mkdir(exist_ok=True,parents=True)
  with (dest/'gt/gt.txt').open('w',newline='') as h:csv.writer(h).writerows(rows)
  ini=configparser.ConfigParser();ini.read(Path(source['path']).parent.parent/'seqinfo.ini');ini['Sequence']['seqLength']=str(N)
  with (dest/'seqinfo.ini').open('w') as h:ini.write(h)
  manifest.append(dict(scene=seq,frames=N,source_GT_sha256=source['sha256'],evaluation_GT_sha256=n.digest(dest/'gt/gt.txt')))
 n.save(OUT/'full_GT_manifest.json',manifest);n.LAYOUT={'splits':{'full_train':json.loads((OUT/'full_layout.json').read_text())}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(OUT/'evaluation_GT/full_train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((OUT/'full_methods.json').read_text());n.evaluate_tracking('full_train',methods,cls,metrics);r=list(csv.DictReader(open(OUT/'tracking/full_train/metrics.csv')));checks=0
 for a in r:
  if not a['variant'].startswith('closed_control_'):continue
  b=next(x for x in r if x['variant']==a['variant'].replace('closed_control_','V138_') and x['sequence']==a['sequence'])
  for k in a:
   if k not in ['variant','sequence']:assert float(a[k])==float(b[k])
  checks+=1
 n.save(OUT/'full_evaluation_complete.json',dict(closed_control_metric_rows_exact=checks,independent_IDTP_checks=len(methods)*len(p['scenes']),no_model_selection=True,not_independent_validation=True))
if __name__=='__main__':main()

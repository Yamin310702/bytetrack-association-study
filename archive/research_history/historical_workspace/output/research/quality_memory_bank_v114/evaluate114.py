import common114 as c,json,argparse,csv

def main(phase):
 p=c.verify();done=json.loads((c.OUT/f'{phase}_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);assert not (c.OUT/f'{phase}_evaluation_started.json').exists();c.save(c.OUT/f'{phase}_evaluation_started.json',dict(all_predictions_locked_before_GT=True));n=c.module('native114_'+phase,c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;layout=json.loads((c.OUT/f'{phase}_layout.json').read_text());n.LAYOUT={'splits':{phase:layout}};cls,metrics=n.modules();gt=c.ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train' if phase=='train' else c.Path(c.prev.parent.verify()['data_root'])/'train'
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=phase=='train',PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((c.OUT/f'{phase}_methods.json').read_text());n.evaluate_tracking(phase,methods,cls,metrics);rows=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));idx={(r['variant'],r['sequence']):r for r in rows};count=0
 if phase=='train':
  old=list(csv.DictReader((c.old.OUT/'tracking/oof_train/metrics.csv').open()))
  for seed in c.SEEDS:
   method=f'NN_s{seed}_b{p["biases"][str(seed)]}'
   for r in old:
    if r['variant']!=method:continue
    got=idx[f'V95_s{seed}',r['sequence']]
    for k in r:
     if k!='variant':assert got[k]==r[k],(seed,k)
    count+=1
 else:
  old=list(csv.DictReader((c.prev.parent.OUT/'tracking/external/metrics.csv').open()))
  for r in old:
   if r['variant'] not in ['V82']+[f'V95_s{s}' for s in c.SEEDS]:continue
   assert r==idx[r['variant'],r['sequence']];count+=1
 c.save(c.OUT/f'{phase}_evaluation_complete.json',dict(native_combined=True,independent_IDTP_checks=len(methods)*len(layout),exact_reference_metric_rows=count));print('V114 native evaluation complete',phase,count,'reference rows exact',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['train','external'],required=True);main(a.parse_args().phase)

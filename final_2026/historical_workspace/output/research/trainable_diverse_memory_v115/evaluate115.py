import common115 as c,json,csv,argparse

def main(phase):
 p=c.verify();done=json.loads((c.OUT/f'{phase}_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);assert not(c.OUT/f'{phase}_evaluation_started.json').exists();c.save(c.OUT/f'{phase}_evaluation_started.json',dict(predictions_locked_before_GT=True));n=c.module('native115_'+phase,c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;layout=json.loads((c.OUT/f'{phase}_layout.json').read_text());n.LAYOUT={'splits':{phase:layout}};cls,metrics=n.modules();gt=c.ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train' if phase=='train' else c.Path(c.reference.prev.parent.verify()['data_root'])/'train'
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=phase=='train',PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((c.OUT/f'{phase}_methods.json').read_text());n.evaluate_tracking(phase,methods,cls,metrics);rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));ix={(r['variant'],r['sequence']):r for r in rr};prior=c.reference.OUT/f'tracking/{phase}/metrics.csv';old=list(csv.DictReader(prior.open()));count=0
 for r in old:
  if r['variant'] not in ['V82']+[f'V95_s{s}' for s in p['seeds']]:continue
  assert r==ix[r['variant'],r['sequence']];count+=1
 c.save(c.OUT/f'{phase}_evaluation_complete.json',dict(native_combined=True,independent_IDTP_checks=len(methods)*len(layout),baseline_metric_rows_exact=count))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['train','external'],required=True);main(a.parse_args().phase)

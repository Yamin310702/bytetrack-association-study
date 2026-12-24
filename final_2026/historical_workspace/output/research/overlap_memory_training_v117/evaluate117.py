import common117 as c,json,csv
p=c.verify();done=json.loads((c.OUT/'train_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);assert not(c.OUT/'evaluation_started.json').exists();c.save(c.OUT/'evaluation_started.json',dict(predictions_locked_before_GT=True));n=c.module('native117',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;layout=json.loads((c.OUT/'train_layout.json').read_text());n.LAYOUT={'splits':{'train':layout}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;methods=json.loads((c.OUT/'train_methods.json').read_text());n.evaluate_tracking('train',methods,cls,metrics);rr=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));old=list(csv.DictReader((c.previous.OUT/'tracking/train/metrics.csv').open()));ix={(r['variant'],r['sequence']):r for r in old};count=0
for r in rr:
 name=r['variant']
 if name.startswith('trained_overlap_read_'):continue
 if name.startswith('original_memory_'):name=name.replace('original_memory_','corrupt_')+'_original'
 if name.startswith('unretrained_overlap_read_'):name=name.replace('unretrained_overlap_read_','corrupt_')+'_target_read'
 x=dict(r);x['variant']=name;assert x==ix[name,r['sequence']],(name,r['sequence']);count+=1
c.save(c.OUT/'evaluation_complete.json',dict(native_combined=True,independent_IDTP_checks=len(methods)*len(layout),archived_metric_rows_exact=count))

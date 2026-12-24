"""Post-result diagnostic ONLY: untrained safety branch, no selection eligibility.
At initialization risk logit=-3 for every edge, so penalty=4*sigmoid(-3).
Tests whether gains can be obtained by a constant no-match margin shift.
"""
import common129 as c
import json,csv,sys
def predict():
 import numpy as np,torch
 from model129 import Safety,Adapter,load
 from model95 import load as loadbase
 from decoder96 import Decoder,export
 p=c.verify();assert not (c.OUT/'uniform_diagnostic_plan.json').exists();c.save(c.OUT/'uniform_diagnostic_plan.json',dict(post_training_diagnostic=True,not_selectable=True,setting='Original initialization, risklogit=-3, strength1, constantpenalty4sigmoid(-3); no calibration or new thresholds.',original_selection_sha256=c.sha(c.OUT/'selection.json'),script_sha256=c.sha(__file__),before_uniform_prediction=True));torch.set_num_threads(1);files=[]
 for seq in p['scenes']:
  models={}
  for seed in p['seeds']:
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==seq));_,meta=load(c.OUT/'models'/f's{seed}'/f'{seq}.pt');torch.manual_seed(seed);risk=Safety(meta['norm']).eval().requires_grad_(False);models[seed]=Adapter(base,risk,1.)
  dec=Decoder(models,{s:p['biases'][str(s)] for s in p['seeds']});rows={s:[] for s in p['seeds']}
  for fr in c.records(seq):
   if fr['frame']>p['train_end'][seq]:break
   for m in models.values():m.bind(fr['extended'])
   for s,out in dec.apply(fr['frame'],fr['outputs'],fr['extended']).items():rows[s].extend(export(out))
  for s,rr in rows.items():
   f=c.OUT/'tracking/uniform/MOT17/trackers'/f'untrained_s{s}'/'data'/f'{seq}.txt';f.parent.mkdir(parents=True,exist_ok=True)
   with f.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(f.with_suffix('.json'),dict(prediction_sha256=c.sha(f),GT_runtime=False));files.append(dict(path=str(f),sha256=c.sha(f)))
  c.save(c.OUT/'uniform_actions'/f'{seq}.json',dict(actions=dec.actions,collisions=dec.collisions))
 c.save(c.OUT/'uniform_prediction_lock.json',dict(files=files,GT_runtime=False))
def evaluate():
 import importlib.util
 p=c.verify();q=json.loads((c.OUT/'uniform_diagnostic_plan.json').read_text());assert c.sha(c.OUT/'selection.json')==q['original_selection_sha256'];assert c.sha(__file__)==q['script_sha256'];lock=json.loads((c.OUT/'uniform_prediction_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 spec=importlib.util.spec_from_file_location('uniform_native129',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=c.OUT;n.LAYOUT={'splits':{'uniform':json.loads((c.OUT/'layout.json').read_text())}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking('uniform',[f'untrained_s{s}' for s in p['seeds']],cls,metrics);c.save(c.OUT/'uniform_diagnostic_complete.json',dict(independent_IDTP_checks=9,not_selectable=True,original_selection_unchanged=c.sha(c.OUT/'selection.json')==q['original_selection_sha256']))
if __name__=='__main__':predict() if sys.argv[1]=='predict' else evaluate()

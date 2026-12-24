"""Stress diagnostic on ALREADY OBSERVED DanceTrack sequences. Not independent validation."""
import common as c
import numpy as np,torch,json,csv,shutil
from tracker import Tracker
from solution_model import load,predict

def main():
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);prior=c.ROOT/'external_holdout_v55/results';oldplan=json.loads((prior/'evaluation_plan.json').read_text());seqs=json.loads((prior/'readiness.json').read_text())['sequences'];phase='observed_transfer';root=c.OUT/'tracking'/phase/'MOT17/trackers';methods=[]
 c.save(c.OUT/'observed_transfer_scope.json',dict(already_observed_sequences=True,not_independent_test=True,no_training_or_selection_on_these_labels=True,source_plan_sha256=c.sha(prior/'evaluation_plan.json'),all_predeclared_V56_arms_reported=True))
 for mi in p['models']:
  seed=mi['seed'];base=f'original_s{seed}';methods.append(base)
  for s in seqs:
   source=prior/'tracking/external/MOT17/trackers'/f'original_V31_s{seed}'/'data'/f'{s["sequence"]}.txt';meta=json.loads(source.with_suffix('.json').read_text());assert c.sha(source)==meta['prediction_sha256'];dest=root/base/'data'/f'{s["sequence"]}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),frozen_reference=True))
  for arm in p['arms']:
   method=f'{arm}_s{seed}';methods.append(method);path=c.OUT/'models'/arm/f's{seed}'/'best.pt';m,info=load(path);before={k:v.clone() for k,v in m.state_dict().items()};fn=predict(m,arm)
   for s in seqs:
    cache=prior/'cache'/f'{s["sequence"]}.npz';assert c.sha(cache)==json.loads(cache.with_suffix('.json').read_text())['sha256'];zz=np.load(cache);z={k:zz[k] for k in zz.files};t=Tracker(s['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[]
    for f in range(1,s['frames']+1):
     lo,hi=z['offsets'][f-1:f+1]
     for ff,tid,x,y,x2,y2,score in t.update(z['boxes'][lo:hi],z['reid'][lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());target=root/method/'data'/f'{s["sequence"]}.txt';target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
    c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),GT_runtime=False,model_sha256=c.sha(path),already_observed_not_independent=True));print('OBSERVED TRANSFER',method,s['sequence'],flush=True)
 n=c.module('v56_transfer_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{s['sequence']:dict(validation_frames=s['frames']) for s in seqs}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.Path(oldplan['data_root'])/'train'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s['sequence']:s['frames'] for s in seqs});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,methods,cls,metrics);print('OBSERVED TRANSFER METRICS COMPLETE',flush=True)
if __name__=='__main__':main()

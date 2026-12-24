"""Post-training stress diagnostic; already observed sequences, never fresh holdout."""
import common as c
import torch,numpy as np,json,csv,shutil
from tracker import Tracker
from network import load,scorer
def main():
 p=c.prepare();torch.set_num_threads(1);prior=c.ROOT/'external_holdout_v55/results';old=json.loads((prior/'evaluation_plan.json').read_text());seqs=json.loads((prior/'readiness.json').read_text())['sequences'];phase='observed_transfer';root=c.OUT/'tracking'/phase/'MOT17/trackers';methods=[];checks=[]
 scope=dict(already_observed_sequences=True,independent_confirmation=False,no_training_or_checkpoint_selection_on_these_labels=True,post_training_diagnostic_added_after_MOT_development_result=True,all_three_seeds_and_both_training_arms=True,no_retraining_or_reselection_from_transfer_metrics=True,models={str(c.OUT/'models'/arm/f's{seed}'/'best.pt'):c.sha(c.OUT/'models'/arm/f's{seed}'/'best.pt') for arm in p['arms'] for seed in p['seeds']},source_plan_sha256=c.sha(prior/'evaluation_plan.json'),script_sha256=c.sha(__file__))
 f=c.OUT/'observed_transfer_scope.json'
 if f.exists():assert json.loads(f.read_text())==scope
 else:c.save(f,scope)
 for mi in p['models']:
  seed=mi['seed'];method=f'original_s{seed}';methods.append(method)
  for s in seqs:
   source=c.V56/'results/tracking/observed_transfer/MOT17/trackers'/method/'data'/f'{s["sequence"]}.txt';dest=root/method/'data'/f'{s["sequence"]}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),source=str(source)))
  for arm in p['arms']:
   method=f'{arm}_s{seed}';methods.append(method);path=c.OUT/'models'/arm/f's{seed}'/'best.pt';m,meta=load(path);before={k:v.clone() for k,v in m.state_dict().items()};fn=scorer(m)
   for s in seqs:
    cp=prior/'cache'/f'{s["sequence"]}.npz';assert c.sha(cp)==json.loads(cp.with_suffix('.json').read_text())['sha256']
    with np.load(cp) as zz:z={k:zz[k] for k in zz.files}
    t=Tracker(s['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[]
    for frame in range(1,s['frames']+1):
     lo,hi=z['offsets'][frame-1:frame+1]
     for ff,tid,x,y,x2,y2,score in t.update(z['boxes'][lo:hi],z['reid'][lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());dest=root/method/'data'/f'{s["sequence"]}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as h:csv.writer(h).writerows(rows)
    if meta['best_epoch']==0:
     source=root/f'original_s{seed}'/'data'/f'{s["sequence"]}.txt';assert np.array_equal(np.array(rows),np.loadtxt(source,delimiter=',',ndmin=2))
    c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),model_sha256=c.sha(path),GT_runtime=False,already_observed_not_independent=True));checks.append(dict(scene=s['sequence'],arm=arm,seed=seed,model_unchanged=True));print('TRANSFER',method,s['sequence'],flush=True)
 n=c.module('v57_transfer_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{s['sequence']:dict(validation_frames=s['frames']) for s in seqs}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.Path(old['data_root'])/'train'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s['sequence']:s['frames'] for s in seqs});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,methods,cls,metrics);c.save(c.OUT/'transfer_checks.json',checks);print('TRANSFER COMPLETE',flush=True)
if __name__=='__main__':main()

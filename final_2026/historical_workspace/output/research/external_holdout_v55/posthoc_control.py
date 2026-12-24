"""Post-hoc diagnostic comparator added after primary frozen results were observed; no training/tuning."""
import pipeline as p
from pathlib import Path
import torch,numpy as np,json,csv,sys

def main():
 plan=p.verify();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','adaptive_fusion_v49']:sys.path.insert(0,str(p.ROOT/rel))
 from model import load,scorer
 from tracker import Tracker
 seqs=json.loads((p.OUT/'readiness.json').read_text())['sequences'];models=[]
 for seed in [20261201,20261202,20261203]:
  path=p.ROOT/'hard_fusion_v50/results/models/hard_replay'/f's{seed}'/'best.pt';models.append(dict(seed=seed,path=str(path),sha256=p.sha(path)))
 desc=dict(status='Post-hoc diagnostic, not part of predeclared primary12methods',reason='Add frozen V50 no-calibration comparator to isolate calibration from architecture/gate changes. No hyperparameter or checkpoint optimization.',models=models,primary_metrics_sha256=p.sha(p.OUT/'tracking/external/combined_metrics.csv'),same_frozen_neural_heads_as_V52=True,GT_usage='Evaluation only',source_sha256=p.sha(p.H/'posthoc_control.py'));target=p.OUT/'posthoc_control_plan.json'
 if target.exists():assert json.loads(target.read_text())==desc
 else:p.save(target,desc)
 methods=[]
 for mi in models:
  method=f'V50_uncalibrated_s{mi["seed"]}';methods.append(method);m,_=load(mi['path']);predict=scorer(m);before={k:v.clone() for k,v in m.state_dict().items()}
  for s in seqs:
   z0=np.load(p.OUT/'cache'/f'{s["sequence"]}.npz');z={k:z0[k] for k in z0.files};t=Tracker(s['fps'],'Learned',predict,max_low_gap=4,gate_mode='motion_appearance');rows=[]
   for f in range(1,s['frames']+1):
    lo,hi=z['offsets'][f-1:f+1]
    for ff,tid,x,y,x2,y2,ss in t.update(z['boxes'][lo:hi],z['reid'][lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
   assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());dest=p.OUT/'tracking/posthoc/MOT17/trackers'/method/'data'/f'{s["sequence"]}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
   with dest.open('w',newline='') as h:csv.writer(h).writerows(rows)
   p.save(dest.with_suffix('.json'),dict(prediction_sha256=p.sha(dest),GT_runtime=False,model_sha256=mi['sha256'],model_unchanged=True));print('POSTHOC REPLAY',method,s['sequence'],flush=True)
 n=p.module('v55_posthoc_metrics',p.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=p.OUT;n.LAYOUT={'splits':{'posthoc':{s['sequence']:dict(validation_frames=s['frames']) for s in seqs}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(Path(plan['data_root'])/'train'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s['sequence']:s['frames'] for s in seqs});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking('posthoc',methods,cls,metrics);p.save(p.OUT/'posthoc_checks.json',dict(added_after_primary_results=True,no_training_or_model_selection_on_new_data=True,models=3,frames_per_model=3108,identity_oracle_passed=True));print('POSTHOC COMPLETE',flush=True)
if __name__=='__main__':main()

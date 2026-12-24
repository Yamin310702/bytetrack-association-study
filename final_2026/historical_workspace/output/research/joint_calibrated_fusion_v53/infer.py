import common as c
import numpy as np,torch,json,csv,shutil
from model import scorer
from joint_model import load,initialize
from tracker import Tracker

def rollout(m,e,z,v):
 t=Tracker(e['info']['fps'],'Learned',scorer(m),max_low_gap=4,gate_mode='motion_appearance');rows=[]
 for f in range(1,e['info']['validation_frames']+1):
  lo,hi=z['offsets'][f-1:f+1]
  for ff,tid,x,y,x2,y2,ss in t.update(z['boxes'][lo:hi],v[lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
 return np.asarray(rows,float).reshape(-1,10)

def main():
 plan=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);phase='validation_development_half';root=c.OUT/'tracking'/phase/'MOT17/trackers';entries=[e for e in plan['inputs'] if e['phase']=='validation'];methods=[];checks=[]
 for e in entries:
  zz=np.load(e['cache']);z={k:zz[k] for k in zz.files};zz.close();v=np.load(e['features'])['reid'];scene=e['sequence']
  for mi in plan['models']:
   seed=mi['seed']
   for name,old in [('original','original'),('V50','V50'),('V52_separate','separate')]:
    method=f'{name}_s{seed}';methods.append(method);source=c.V52/'results/tracking'/phase/'MOT17/trackers'/f'{old}_s{seed}'/'data'/f'{scene}.txt';receipt=json.loads(source.with_suffix('.json').read_text());assert c.sha(source)==receipt['prediction_sha256'];dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),frozen_reference=True))
   initial,_=initialize(mi['path'],False);initial.eval().requires_grad_(False);a=rollout(initial,e,z,v);ref=np.loadtxt(root/f'V52_separate_s{seed}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);assert a.shape==ref.shape and a.tobytes()==ref.tobytes(),'New wrapper initialization mismatch'
   for arm in plan['arms']:
    method=f'{arm}_s{seed}';methods.append(method);path=c.OUT/'models'/arm/f's{seed}'/'best.pt';m,meta=load(path);before={k:x.clone() for k,x in m.state_dict().items()};a=rollout(m,e,z,v);assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:csv.writer(f).writerows(a)
    if meta['best_step']==0:assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
    c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),model_sha256=c.sha(path),best_step=meta['best_step'],GT_runtime=False,model_unchanged=True));checks.append(dict(arm=arm,seed=seed,scene=scene,initial_wrapper_archive_exact=True,model_unchanged=True));print('INFER',scene,method,flush=True)
 n=c.module('v53_native_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{e['sequence']:e['info'] for e in entries}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:i['validation_frames'] for s,i in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,list(dict.fromkeys(methods)),cls,metrics);c.save(c.OUT/'inference_checks.json',dict(runs=checks,initial_wrapper_replays=6,all_initial_archives_byte_exact=True,inference_weights_unchanged=True,GT_runtime=False));print('INFERENCE COMPLETE',flush=True)
if __name__=='__main__':main()

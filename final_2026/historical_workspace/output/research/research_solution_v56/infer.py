import common as c
import torch,numpy as np,csv,json,shutil
from tracker import Tracker
from network import load as base_load,scorer as base_scorer
from solution_model import load,predict,BoundedResidual

def rollout(m,fn,e,z,v):
 t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[]
 for f in range(1,e['info']['validation_frames']+1):
  lo,hi=z['offsets'][f-1:f+1]
  for ff,tid,x,y,x2,y2,ss in t.update(z['boxes'][lo:hi],v[lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
 return np.asarray(rows,float).reshape(-1,10)

def main():
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);phase='validation_development_half';entries=[e for e in p['inputs'] if e['phase']=='validation'];root=c.OUT/'tracking'/phase/'MOT17/trackers';methods=[];checks=[]
 for e in entries:
  zz=np.load(e['cache']);z={k:zz[k] for k in zz.files};v=np.load(e['features'])['reid'];scene=e['sequence']
  for mi in p['models']:
   seed=mi['seed'];method=f'original_s{seed}';methods.append(method);source=c.ROOT/'calibrated_fusion_v52/results/tracking'/phase/'MOT17/trackers'/method/'data'/f'{scene}.txt';dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),source=str(source)));ref=np.loadtxt(source,delimiter=',',ndmin=2)
   b,_=base_load(mi['path']);torch.manual_seed(seed);identity=BoundedResidual(b);identity.eval().requires_grad_(False);a=rollout(identity,predict(identity,'bounded_residual'),e,z,v);assert a.shape==ref.shape and a.tobytes()==ref.tobytes(),'Residual initial policy mismatch'
   for arm in p['arms']:
    method=f'{arm}_s{seed}';methods.append(method);path=c.OUT/'models'/arm/f's{seed}'/'best.pt';m,meta=load(path);before={k:v.clone() for k,v in m.state_dict().items()};a=rollout(m,predict(m,arm),e,z,v);assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as h:csv.writer(h).writerows(a)
    if arm=='bounded_residual' and meta['best_epoch']==0:assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
    c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),GT_runtime=False,model_sha256=c.sha(path),best_epoch=meta['best_epoch']));checks.append(dict(arm=arm,seed=seed,scene=scene,identity_residual_archive_exact=True,inference_weights_unchanged=True));print('TRACKED',scene,method,flush=True)
 n=c.module('v56_native_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{e['sequence']:e['info'] for e in entries}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:i['validation_frames'] for s,i in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,list(dict.fromkeys(methods)),cls,metrics);c.save(c.OUT/'inference_checks.json',dict(runs=checks,identity_residual_6replays_byte_exact=True,GT_runtime=False,independent_test=False));print('MOT METRICS COMPLETE',flush=True)
if __name__=='__main__':main()

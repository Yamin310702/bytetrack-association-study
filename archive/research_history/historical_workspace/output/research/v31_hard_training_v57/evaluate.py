import common as c
import numpy as np,torch,csv,shutil
from network import load,scorer
from tracker import Tracker
def main():
 p=c.prepare();torch.set_num_threads(1);phase='validation_development_half';entries=p['evaluation_inputs'];root=c.OUT/'tracking'/phase/'MOT17/trackers';methods=[];checks=[]
 for e in entries:
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  v=np.load(e['features'])['reid'];scene=e['sequence']
  for mi in p['models']:
   seed=mi['seed'];method=f'original_s{seed}';methods.append(method);source=c.V56/'results/tracking'/phase/'MOT17/trackers'/method/'data'/f'{scene}.txt';dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),source=str(source)))
   for arm in p['arms']:
    method=f'{arm}_s{seed}';methods.append(method);path=c.OUT/'models'/arm/f's{seed}'/'best.pt';m,meta=load(path);before={k:v.clone() for k,v in m.state_dict().items()};t=Tracker(e['info']['fps'],'Learned',scorer(m),max_low_gap=4,gate_mode='baseline');rows=[]
    for f in range(1,e['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1]
     for ff,tid,x,y,x2,y2,s in t.update(z['boxes'][lo:hi],v[lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,s,-1,-1,-1])
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as h:csv.writer(h).writerows(rows)
    if meta['best_epoch']==0:assert np.array_equal(np.array(rows),np.loadtxt(source,delimiter=',',ndmin=2))
    c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),GT_runtime=False,model_sha256=c.sha(path)));checks.append(dict(scene=scene,arm=arm,seed=seed,weights_unchanged=True,GT_runtime=False));print('TRACKED',scene,method,flush=True)
 n=c.module('v57_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{e['sequence']:e['info'] for e in entries}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:i['validation_frames'] for s,i in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,list(dict.fromkeys(methods)),cls,metrics);c.save(c.OUT/'inference_checks.json',checks);print('EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()

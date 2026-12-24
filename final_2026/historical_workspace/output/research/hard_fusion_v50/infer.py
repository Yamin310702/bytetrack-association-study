import common as c
import numpy as np,torch,json,csv,shutil
from model import load,scorer
from tracker import Tracker

def main():
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);phase='validation_development_half';root=c.OUT/'tracking'/phase/'MOT17/trackers';inputs=[e for e in p['inputs'] if e['phase']=='validation'];methods=[]
 for e in inputs:
  zz=np.load(e['cache']);z={k:zz[k] for k in zz.files};zz.close();v=np.load(e['features'])['reid'];scene=e['sequence']
  for seed in p['seeds']:
   for name,oldname in [('original','original'),('V49','adaptive')]:
    method=f'{name}_s{seed}';methods.append(method);source=c.V49/'results/tracking'/phase/'MOT17/trackers'/f'{oldname}_s{seed}'/'data'/f'{scene}.txt';meta=json.loads(source.with_suffix('.json').read_text());assert c.sha(source)==meta['prediction_sha256'];dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),frozen_reference=True))
   for arm in p['arms']:
    method=f'{arm}_s{seed}';methods.append(method);path=c.OUT/'models'/arm/f's{seed}'/'best.pt';m,meta=load(path);before={k:x.clone() for k,x in m.state_dict().items()};t=Tracker(e['info']['fps'],'Learned',scorer(m),max_low_gap=4,gate_mode='motion_appearance');rows=[]
    for f in range(1,e['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1]
     for ff,tid,x,y,x2,y2,ss in t.update(z['boxes'][lo:hi],v[lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
    assert all(torch.equal(x,before[k]) for k,x in m.state_dict().items());target=root/method/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
    if meta['best_epoch']==0:
     reference=np.loadtxt(root/f'V49_s{seed}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);now=np.asarray(rows,float);assert now.shape==reference.shape and now.tobytes()==reference.tobytes()
    c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),model_sha256=c.sha(path),best_epoch=meta['best_epoch'],GT_runtime=False,model_unchanged=True));print('INFER',scene,method,len(rows),flush=True)
 n=c.module('v50_native_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{e['sequence']:e['info'] for e in inputs}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:i['validation_frames'] for s,i in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,list(dict.fromkeys(methods)),cls,metrics);print('METRICS COMPLETE',flush=True)
if __name__=='__main__':main()

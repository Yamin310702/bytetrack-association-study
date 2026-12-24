import settings_unclipped as s
from network_unclipped import load
from runtime_unclipped import centres
import torch,numpy as np,json,csv,argparse,time

def name(seed,kind):return f's{seed}_r640_{kind}'
def main(phase,seed):
    plan=json.loads((s.OUT/'plan.json').read_text());entries=json.loads((s.OUT/'models_frozen.json').read_text());entry=next(r for r in entries if r['seed']==seed);assert s.digest(s.OUT/'models'/f's{seed}'/'best.pt')==entry['sha256']
    if phase=='evaluation':assert s.digest(s.OUT/'validation_summary_frozen.json')==json.loads((s.OUT/'validation_lock.json').read_text())['sha256']
    root=s.OUT/'tracking'/phase;marker=root/'completion'/f's{seed}.json'
    if marker.exists():return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);model,_=load(entry['path']);model.eval().requires_grad_(False);kinds=['KF','CV5','MLP','BLEND'];audits=[];checks=[]
    for scene,info in s.split(phase).items():
        cache=s.cache_path(phase,scene);assert s.digest(cache)==plan['source_caches'][phase][scene];z=np.load(cache);trackers={k:s.Tracker(info['fps'],0,None) for k in kinds};exports={k:[] for k in kinds};totals={k:0. for k in kinds}
        for f in range(1,info['validation_frames']+1):
            b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]]
            for kind in kinds[f%4:]+kinds[:f%4]:
                tick=time.perf_counter();t=trackers[kind];pred,audit=centres(t,f,info['fps'],kind,model);out=t.update(b,np.zeros((len(b),64),np.float32),pred);totals[kind]+=time.perf_counter()-tick;exports[kind].extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out]);audits.append(dict(seed=seed,scene=scene,frame=f,predictor=kind,**audit,outputs=len(out)))
            if f%150==0:print(phase,seed,scene,f,flush=True)
        ref=np.loadtxt(s.V22/'arms/original/tracking'/phase/'MOT17/trackers/s20261201_r640_a000/data'/f'{scene}.txt',delimiter=',',ndmin=2);a=np.array(exports['KF'],float);assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
        for kind,rows in exports.items():
            p=root/'MOT17/trackers'/name(seed,kind)/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('w',newline='') as out:csv.writer(out).writerows(rows)
            s.save(p.with_suffix('.json'),dict(prediction_sha256=s.digest(p),motion_checkpoint_sha256=entry['sha256'],frozen_detector_seed=20261201,predictor=kind,blend_alpha_KF=.5,fresh_changed_history=True))
        checks.append(dict(scene=scene,KF_outputs_exact_archive=True,source_detections_preserved=True,tracking_only_seconds=totals))
    s.write(root/'audit'/f's{seed}.csv',audits);s.save(marker,dict(seed=seed,phase=phase,scenes=checks,model_sha256=entry['sha256'],detector_frozen=True));print('FIVE POSITION TRACKING COMPLETE',phase,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);p.add_argument('--seed',type=int,choices=s.SEEDS,required=True);a=p.parse_args();main(a.phase,a.seed)

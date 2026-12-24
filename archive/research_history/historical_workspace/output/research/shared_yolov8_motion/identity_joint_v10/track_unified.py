"""Frozen trained model at inference; learned identity and motion,GT-free."""
import config_id as c
from unified import load
from id_tracker import Tracker
import contexts,runtime
import torch,numpy as np,json,csv,time,argparse

def name(arm,seed,g):return f'{arm}_s{seed}_g{round(g*100):03d}'
def infer(phase,arm,seed,gammas):
    root=c.OUT/'tracking'/phase;identity=f'{arm}_s{seed}';checkpoint=c.checkpoint(arm,seed);sha=c.digest(checkpoint);marker=root/'inference'/f'{identity}.json'
    if marker.exists():
        info=json.loads(marker.read_text());assert info['checkpoint_sha256']==sha and info['gammas']==gammas;return info['methods']
    m,meta=load(checkpoint);m.eval().requires_grad_(False);audits=[];motionrows=[];frame_rows=[]
    def score(a,b):
        return m.identity_logits(torch.from_numpy(a)[:,None,:],torch.from_numpy(b)[None,:,:]).cpu().numpy()
    for scene,info in c.split(phase).items():
        trackers={g:Tracker(info['fps'],g,score) for g in gammas};histories={g:{} for g in gammas};exports={g:[] for g in gammas}
        reference=c.prior.prior.base.prior.source.create(info['fps']);maps={};chunks=[];offsets=[0]
        for frame in range(1,info['validation_frames']+1):
            orig=info['first_original_frame']+frame-1
            tensor,tr=c.prior.prior.base.prior.source.image_runtime.letterbox(c.prior.prior.base.DATA/scene/'img1'/f'{orig:06d}.jpg')
            with torch.no_grad():
                raw=m.detector(tensor);p3=m.features[0].detach().clone();boxes=c.prior.prior.base.prior.source.image_runtime.detections(raw,tr)
                norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/320;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/320
                vectors=m.descriptors(p3,torch.from_numpy(norm).float()).cpu().numpy() if len(boxes) else np.empty((0,64),np.float32)
                for g,t in trackers.items():
                    centres,ma=runtime.correction_centers(m,t,histories[g],maps,p3,tr,info['fps'],1.)
                    output=t.update(boxes,vectors,centres);contexts.observe(t,boxes,histories[g])
                    if g==0:
                        old=reference.update(boxes,centres);np.testing.assert_array_equal(np.asarray(output),np.asarray(old))
                    for f,tid,x,y,x2,y2,s in output:exports[g].append([f,tid,x,y,x2-x,y2-y,s,-1,-1,-1])
                    frame_rows.append(dict(sequence=scene,variant=name(arm,seed,g),frame=frame,outputs=len(output),motion_predictions=len(centres)))
                    motionrows.extend(dict(sequence=scene,variant=name(arm,seed,g),**r) for r in ma)
                maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
            chunks.append(boxes);offsets.append(offsets[-1]+len(boxes))
        cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.array(offsets))
        for g,t in trackers.items():
            target=root/'MOT17/trackers'/name(arm,seed,g)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(exports[g])
            c.save(target.with_suffix('.json'),dict(prediction_sha256=c.digest(target),checkpoint_sha256=sha,detections_sha256=c.digest(cache),gamma=g))
            audits.extend(dict(sequence=scene,variant=name(arm,seed,g),**r) for r in t.id_audits)
        print(phase,identity,scene,'complete',flush=True)
    c.write(root/'identity_audits'/f'{identity}.csv',audits);c.write(root/'motion_audits'/f'{identity}.csv',motionrows);c.write(root/'frame_inventory'/f'{identity}.csv',frame_rows)
    methods=[name(arm,seed,g) for g in gammas];c.save(marker,dict(methods=methods,gammas=gammas,checkpoint_sha256=sha,
        same_detections_for_gamma=True,gamma0_full_window_original_tracker_exact=True,no_GT_runtime_inputs=True))
    return methods

def main(phase):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    methods=[]
    if phase=='evaluation':frozen=json.loads((c.OUT/'selection_frozen.json').read_text())
    for arm in c.ARMS:
        for seed in c.SEEDS:
            start=time.monotonic()
            while not (c.folder(arm,seed)/'summary.json').exists():
                log=c.HERE/f'train_{seed}.log'
                if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError(str(log))
                assert time.monotonic()-start<1800;time.sleep(2)
            if arm=='data_control':gammas=[0.]
            elif phase=='validation':gammas=c.GAMMAS
            else:
                path=c.OUT/'selection'/f'{seed}.json';assert c.digest(path)==frozen[str(seed)]['selection_sha256'];choice=json.loads(path.read_text());gammas=sorted({0.,.1,choice['gamma']})
            methods+=infer(phase,arm,seed,gammas)
    results=c.prior.evaluate(c.OUT/'tracking'/phase,c.split(phase),methods)
    if phase=='validation':
        for seed in c.SEEDS:
            rows=[r for r in results if r['variant'].startswith(f'identity_s{seed}_')]
            best=max(rows,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],-int(r['variant'].rsplit('g',1)[1])))
            gamma=int(best['variant'].rsplit('g',1)[1])/100
            c.save(c.OUT/'selection'/f'{seed}.json',dict(seed=seed,gamma=gamma,validation_metrics=best,checkpoint_sha256=c.digest(c.checkpoint('identity',seed)),
                source='Only validation09/13;no old model fallback;gamma0means identity-trained features with direct identity scoring off.'))
        c.save(c.OUT/'selection_frozen.json',{str(seed):dict(selection_sha256=c.digest(c.OUT/'selection'/f'{seed}.json')) for seed in c.SEEDS})
    else:
        for seed in c.SEEDS:assert c.digest(c.OUT/'selection'/f'{seed}.json')==frozen[str(seed)]['selection_sha256']
        c.save(c.OUT/'tracking_checks.json',dict(full636_validation=True,full625_evaluation=True,selections_frozen_before_evaluation=True,
            gamma0_exact_original_tracker=True,same_detections_within_model=True,no_GT_inputs=True,no_new_recovery_stage=True))
    print(phase,'COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)

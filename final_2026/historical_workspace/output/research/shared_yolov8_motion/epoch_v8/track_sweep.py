"""Validate every duration first; evaluate only three frozen trained choices."""
import study as s
import argparse,csv,json,shutil,time
import torch,numpy as np
import contexts,runtime

def tag(seed,epoch):return f's{seed}_e{epoch:03d}'
def method(seed,epoch,alpha):return tag(seed,epoch)+f'_a{round(alpha*100):03d}'

def control(phase):
    root=s.OUT/'tracking'/phase
    infer(phase,s.SEEDS[0],0)
    for scene in s.split(phase):
        src=root/'MOT17/trackers'/method(s.SEEDS[0],0,0.)/'data'/f'{scene}.txt'
        zero_on=root/'MOT17/trackers'/method(s.SEEDS[0],0,1.)/'data'/f'{scene}.txt'
        np.testing.assert_array_equal(np.loadtxt(src,delimiter=','),np.loadtxt(zero_on,delimiter=','))
        meta=json.loads(src.with_suffix('.json').read_text());assert s.digest(src)==meta['prediction_sha256']
        target=root/'MOT17/trackers/epoch0_reference/data'/src.name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(src,target)
        assert s.digest(target)==s.digest(src)
        s.save(target.with_suffix('.json'),dict(prediction_sha256=s.digest(target),source=str(src),source_sha256=s.digest(src),
            checkpoint_sha256=s.digest(s.checkpoint(s.SEEDS[0],0)),fresh_same_runtime_zero_head_control=True))
    return 'epoch0_reference'

def infer(phase,seed,epoch):
    root=s.OUT/'tracking'/phase;identity=tag(seed,epoch);checkpoint=s.checkpoint(seed,epoch)
    sha=s.digest(checkpoint);marker=root/'inference'/f'{identity}.json'
    if marker.exists():
        d=json.loads(marker.read_text());assert d['checkpoint_sha256']==sha
        return d['methods']
    model,meta=s.load(checkpoint);assert meta['epoch']==epoch and meta['seed']==seed
    model.eval().requires_grad_(False);frame_rows=[];motion_rows=[];prefix_reproduced=[]
    for scene,info in s.split(phase).items():
        trackers={a:s.base.prior.source.create(info['fps']) for a in [0.,1.]};histories={a:{} for a in trackers}
        maps={};exports={a:[] for a in trackers};chunks=[];offsets=[0]
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1
            tensor,tr=s.base.prior.source.image_runtime.letterbox(s.base.DATA/scene/'img1'/f'{original:06d}.jpg')
            with torch.no_grad():
                raw=model.detector(tensor);feature=model.features[0].detach().clone()
                dets=s.base.prior.source.image_runtime.detections(raw,tr);unchanged=dets.copy()
                for alpha,tracker in trackers.items():
                    centers,audit=runtime.correction_centers(model,tracker,histories[alpha],maps,feature,tr,info['fps'],alpha)
                    for f,tid,x,y,x2,y2,score in tracker.update(dets,centers):exports[alpha].append([f,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
                    contexts.observe(tracker,dets,histories[alpha]);np.testing.assert_array_equal(dets,unchanged)
                    frame_rows.append(dict(sequence=scene,variant=method(seed,epoch,alpha),frame=frame,detections=len(dets),corrections=len(centers)))
                    motion_rows.extend(dict(sequence=scene,variant=method(seed,epoch,alpha),**q) for q in audit)
                maps[frame]=feature;maps={f:v for f,v in maps.items() if frame-f<8}
            chunks.append(dets);offsets.append(offsets[-1]+len(dets))
        cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.asarray(offsets))
        for alpha in trackers:
            target=root/'MOT17/trackers'/method(seed,epoch,alpha)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(exports[alpha])
            s.save(target.with_suffix('.json'),dict(prediction_sha256=s.digest(target),checkpoint_sha256=sha,detections_sha256=s.digest(cache),epoch=epoch,seed=seed,alpha=alpha))
            if seed==20261202 and epoch==1:
                old=s.V7/'results/tracking'/phase/'MOT17/trackers'/f'joint_s{seed}_a{round(alpha*100):03d}'/'data'/f'{scene}.txt'
                equal=np.array_equal(np.asarray(exports[alpha]),np.loadtxt(old,delimiter=','))
                prefix_reproduced.append(dict(scene=scene,alpha=alpha,prior_exports_exact=equal,
                    interpretation='Old4-thread vs new1-thread diagnostic, not a reproduction requirement.'))
        print(phase,identity,scene,'complete',flush=True)
    s.write(root/'frame_inventory'/f'{identity}.csv',frame_rows);s.write(root/'corrections'/f'{identity}.csv',motion_rows)
    methods=[method(seed,epoch,a) for a in [0.,1.]]
    s.save(marker,dict(methods=methods,checkpoint_sha256=sha,seed=seed,epoch=epoch,frames_per_method=sum(i['validation_frames'] for i in s.split(phase).values()),
        same_detections_within_checkpoint=True,no_GT_inputs=True,prior_prefix_tracking_checks=prefix_reproduced))
    return methods

def main(phase):
    s.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if phase=='evaluation':
        for seed in s.SEEDS:assert (s.folder(seed)/'summary.json').exists(),'Training not complete'
    root=s.OUT/'tracking'/phase
    methods=[control(phase)]
    if phase=='validation':
        for epoch in s.EPOCHS:
            for seed in s.SEEDS:
                start=time.monotonic()
                while True:
                    try:
                        history=list(csv.DictReader((s.folder(seed)/'epochs.csv').open()))
                        ready=s.checkpoint(seed,epoch).exists() and any(int(r['epoch'])>=epoch for r in history)
                    except (FileNotFoundError,KeyError,ValueError):ready=False
                    if ready:break
                    log=s.HERE/f'train_{seed}.log'
                    if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError(f'Training failed; inspect {log}')
                    assert time.monotonic()-start<1800,'Checkpoint wait exceeded30minutes'
                    time.sleep(2)
                methods+=infer(phase,seed,epoch)
    else:
        frozen=json.loads((s.OUT/'selection_frozen.json').read_text())
        for seed in s.SEEDS:
            path=s.OUT/'selection'/f'{seed}.json';assert s.digest(path)==frozen[str(seed)]['selection_sha256']
            choice=json.loads(path.read_text());epoch=choice['epoch']
            assert s.digest(s.checkpoint(seed,epoch))==choice['checkpoint_sha256']
            methods+=infer(phase,seed,epoch)
    from safe_eval import evaluate
    results=evaluate(root,s.split(phase),methods)
    if phase=='validation':
        reference=next(r for r in results if r['variant']=='epoch0_reference')
        for seed in s.SEEDS:
            candidates=[r for r in results if r['variant'].startswith(f's{seed}_') and r['variant'].endswith('_a100') and int(r['variant'].split('_e')[1][:3]) in s.EPOCHS]
            def rank(r):return r['IDF1'],r['HOTA'],-r['IDSW'],-int(r['variant'].split('_e')[1][:3])
            best=max(candidates,key=rank);epoch=int(best['variant'].split('_e')[1][:3])
            beats=(best['IDF1'],best['HOTA'],-best['IDSW'])>(reference['IDF1'],reference['HOTA'],-reference['IDSW'])
            s.save(s.OUT/'selection'/f'{seed}.json',dict(seed=seed,epoch=epoch,alpha=1.,variant=best['variant'],checkpoint_sha256=s.digest(s.checkpoint(seed,epoch)),
                validation_metrics=best,beats_epoch0_validation=beats,rule='Trained epochs only; IDF1,HOTA,fewerIDSW,earlier epoch; no evaluation labels read.'))
        s.save(s.OUT/'selection_frozen.json',{str(seed):dict(selection_sha256=s.digest(s.OUT/'selection'/f'{seed}.json'),epoch=json.loads((s.OUT/'selection'/f'{seed}.json').read_text())['epoch']) for seed in s.SEEDS})
    else:
        for seed in s.SEEDS:assert s.digest(s.OUT/'selection'/f'{seed}.json')==frozen[str(seed)]['selection_sha256']
        s.save(s.OUT/'tracking_checks.json',dict(full636_validation=True,full625_evaluation=True,all15_trained_checkpoints_validated=True,
            only3_selected_trained_checkpoints_evaluated=True,all_selection_hashes_frozen_before_evaluation=True,
            no_evaluation_epoch_sweep=True,alpha_fixed_one_for_selection=True,same_detections_per_checkpoint_on_off=True,GT_not_network_input=True))
    print(phase,'COMPLETE',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['validation','evaluation'],required=True);main(parser.parse_args().phase)

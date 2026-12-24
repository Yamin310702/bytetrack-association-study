"""Only loss weight varies; select on validation, compare with trained lambda10."""
import config_balance as c
import argparse,csv,json,time,shutil
import torch,numpy as np
import contexts,runtime

def tag(seed,w):return f's{seed}_l{w:03d}'
def name(seed,w,a):return tag(seed,w)+f'_a{round(a*100):03d}'

def reuse(phase,seed,w):
    if w!=10:return False
    oldroot=c.V8/'results/tracking'/phase;identity=f's{seed}_e004';marker=oldroot/'inference'/f'{identity}.json'
    if not marker.exists():return False
    ck=c.digest(c.checkpoint(seed,w));old=json.loads(marker.read_text());assert old['checkpoint_sha256']==ck and old['same_detections_within_checkpoint']
    root=c.OUT/'tracking'/phase
    for scene in c.split(phase):
        for a in [0.,1.]:
            source=oldroot/'MOT17/trackers'/f'{identity}_a{round(a*100):03d}'/'data'/f'{scene}.txt'
            meta=json.loads(source.with_suffix('.json').read_text());assert c.digest(source)==meta['prediction_sha256'] and meta['checkpoint_sha256']==ck
            target=root/'MOT17/trackers'/name(seed,w,a)/'data'/source.name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert c.digest(target)==c.digest(source)
            else:shutil.copy2(source,target)
            c.save(target.with_suffix('.json'),dict(prediction_sha256=c.digest(target),checkpoint_sha256=ck,source=str(source),
                source_sha256=c.digest(source),weight=w,epoch=4,seed=seed,alpha=a,reused_exact_control=True))
    c.save(root/'inference'/f'{tag(seed,w)}.json',dict(methods=[name(seed,w,a) for a in [0.,1.]],checkpoint_sha256=ck,
        same_detections_within_checkpoint=True,no_GT_inputs=True,reused_V8_exact_control=True,frames_per_method=sum(v['validation_frames'] for v in c.split(phase).values())))
    print(phase,tag(seed,w),'reused exact V8 checkpoint/exports',flush=True)
    return True

def infer(phase,seed,w):
    root=c.OUT/'tracking'/phase;identity=tag(seed,w);checkpoint=c.checkpoint(seed,w);sha=c.digest(checkpoint)
    marker=root/'inference'/f'{identity}.json';methods=[name(seed,w,a) for a in [0.,1.]]
    if marker.exists():assert json.loads(marker.read_text())['checkpoint_sha256']==sha;return methods
    if reuse(phase,seed,w):return methods
    model,meta=c.load(checkpoint);assert meta['seed']==seed and meta['epoch']==4
    if w!=10:assert meta['weight']==w
    model.eval().requires_grad_(False);frames=[];motions=[]
    for scene,info in c.split(phase).items():
        trackers={a:c.prior.base.prior.source.create(info['fps']) for a in [0.,1.]};histories={a:{} for a in trackers}
        maps={};exports={a:[] for a in trackers};chunks=[];offsets=[0]
        for frame in range(1,info['validation_frames']+1):
            orig=info['first_original_frame']+frame-1
            tensor,tr=c.prior.base.prior.source.image_runtime.letterbox(c.prior.base.DATA/scene/'img1'/f'{orig:06d}.jpg')
            with torch.no_grad():
                raw=model.detector(tensor);feature=model.features[0].detach().clone()
                boxes=c.prior.base.prior.source.image_runtime.detections(raw,tr);immutable=boxes.copy()
                for a,tracker in trackers.items():
                    centres,audit=runtime.correction_centers(model,tracker,histories[a],maps,feature,tr,info['fps'],a)
                    for f,tid,x,y,x2,y2,score in tracker.update(boxes,centres):exports[a].append([f,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
                    contexts.observe(tracker,boxes,histories[a]);np.testing.assert_array_equal(boxes,immutable)
                    frames.append(dict(sequence=scene,variant=name(seed,w,a),frame=frame,detections=len(boxes),corrections=len(centres)))
                    motions.extend(dict(sequence=scene,variant=name(seed,w,a),**q) for q in audit)
                maps[frame]=feature;maps={f:v for f,v in maps.items() if frame-f<8}
            chunks.append(boxes);offsets.append(offsets[-1]+len(boxes))
        cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.asarray(offsets))
        for a in trackers:
            target=root/'MOT17/trackers'/name(seed,w,a)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(exports[a])
            c.save(target.with_suffix('.json'),dict(prediction_sha256=c.digest(target),checkpoint_sha256=sha,detections_sha256=c.digest(cache),
                seed=seed,weight=w,epoch=4,alpha=a))
        print(phase,identity,scene,'complete',flush=True)
    c.write(root/'frame_inventory'/f'{identity}.csv',frames);c.write(root/'corrections'/f'{identity}.csv',motions)
    c.save(marker,dict(methods=methods,checkpoint_sha256=sha,same_detections_within_checkpoint=True,no_GT_inputs=True,
        reused_V8_exact_control=False,frames_per_method=sum(v['validation_frames'] for v in c.split(phase).values())))
    return methods

def main(phase):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    methods=[]
    if phase=='validation':
        for w in [10,1,100]:
            for seed in c.SEEDS:
                start=time.monotonic()
                while w!=10 and not (c.folder(seed,w)/'summary.json').exists():
                    log=c.HERE/f'train_{seed}.log'
                    if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError(f'Inspect {log}')
                    assert time.monotonic()-start<1800;time.sleep(2)
                methods+=infer(phase,seed,w)
    else:
        frozen=json.loads((c.OUT/'selection_frozen.json').read_text())
        for seed in c.SEEDS:
            path=c.OUT/'selection'/f'{seed}.json';assert c.digest(path)==frozen[str(seed)]['selection_sha256']
            chosen=json.loads(path.read_text())['weight']
            for w in sorted({10,chosen}):methods+=infer(phase,seed,w)
    results=c.evaluate(c.OUT/'tracking'/phase,c.split(phase),methods)
    if phase=='validation':
        for seed in c.SEEDS:
            candidates=[r for r in results if r['variant'].startswith(f's{seed}_') and r['variant'].endswith('_a100')]
            def weight(r):return int(r['variant'].split('_l')[1][:3])
            best=max(candidates,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],weight(r)==10,-weight(r)))
            w=weight(best)
            c.save(c.OUT/'selection'/f'{seed}.json',dict(seed=seed,weight=w,epoch=4,alpha=1.,checkpoint_sha256=c.digest(c.checkpoint(seed,w)),
                validation_metrics=best,rule='Only validation636frames;IDF1,HOTA,fewerIDSW,preferlambda10tie;no alpha/epoch/test selection.'))
        c.save(c.OUT/'selection_frozen.json',{str(seed):dict(weight=json.loads((c.OUT/'selection'/f'{seed}.json').read_text())['weight'],
            selection_sha256=c.digest(c.OUT/'selection'/f'{seed}.json')) for seed in c.SEEDS})
    else:
        for seed in c.SEEDS:assert c.digest(c.OUT/'selection'/f'{seed}.json')==frozen[str(seed)]['selection_sha256']
        c.save(c.OUT/'tracking_checks.json',dict(all9_models_validation=True,full636_validation=True,full625_evaluation=True,
            only_lambda10_controls_and_selected_weights_evaluated=True,all_choices_frozen_before_evaluation=True,
            same_detections_within_model_on_off=True,no_GT_network_inputs=True,corrected_identity_oracle_all_methods=True))
    print(phase,'COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)

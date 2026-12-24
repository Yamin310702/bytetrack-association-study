"""Full-window inference of own v7 model; causal motion; no GT model inputs."""
import setup as s
from network import JointModel,load
import json,csv
import torch,numpy as np
import contexts
import runtime

def split(phase):
    all_info=json.loads(s.SPLIT.read_text())
    return {scene:all_info[scene] for scene in (s.VALIDATION if phase=='validation' else s.TEST)}
def name(identity,alpha):return f'{identity}_a{round(alpha*100):03d}'

def infer(phase,identity,model,alphas,checkpoint_hash):
    root=s.OUT/'tracking'/phase;marker=root/'inference'/f'{identity}.json'
    if marker.exists():return json.loads(marker.read_text())['methods']
    model.eval().requires_grad_(False);frame_rows=[];motion_rows=[]
    for scene,info in split(phase).items():
        trackers={a:s.prior.source.create(info['fps']) for a in alphas};histories={a:{} for a in alphas}
        maps={};exports={a:[] for a in alphas};chunks=[];offsets=[0]
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1
            tensor,tr=s.prior.source.image_runtime.letterbox(s.DATA/scene/'img1'/f'{original:06d}.jpg')
            with torch.no_grad():
                raw=model.detector(tensor);feature=model.features[0].detach().clone()
                dets=s.prior.source.image_runtime.detections(raw,tr);unchanged=dets.copy()
                for alpha,tracker in trackers.items():
                    centers,audit=runtime.correction_centers(model,tracker,histories[alpha],maps,feature,tr,info['fps'],alpha)
                    for f,tid,x,y,x2,y2,score in tracker.update(dets,centers):exports[alpha].append([f,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
                    contexts.observe(tracker,dets,histories[alpha]);np.testing.assert_array_equal(dets,unchanged)
                    frame_rows.append(dict(sequence=scene,variant=name(identity,alpha),frame=frame,detections=len(dets),applied_corrections=len(centers)))
                    motion_rows.extend(dict(sequence=scene,variant=name(identity,alpha),**q) for q in audit)
                maps[frame]=feature;maps={f:v for f,v in maps.items() if frame-f<8}
            chunks.append(dets);offsets.append(offsets[-1]+len(dets))
            if frame%150==0:print(phase,identity,scene,frame,flush=True)
        cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.asarray(offsets))
        if identity=='warm':
            # Exact zero-motion dispatch plus old reference reproducibility.
            np.testing.assert_array_equal(np.asarray(exports[0.]),np.asarray(exports[1.]))
            if phase=='evaluation':
                old=np.loadtxt(s.prior.source.V2/'results/MOT17/trackers/joint_KF/data'/f'{scene}.txt',delimiter=',')
                np.testing.assert_array_equal(np.asarray(exports[0.]),old)
        for alpha in alphas:
            target=root/'MOT17/trackers'/name(identity,alpha)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(exports[alpha])
            s.save(target.with_suffix('.json'),dict(prediction_sha256=s.digest(target),checkpoint_sha256=checkpoint_hash,
                detections_sha256=s.digest(cache),frames=info['validation_frames'],alpha=alpha))
    s.write(root/'frame_inventory'/f'{identity}.csv',frame_rows);s.write(root/'corrections'/f'{identity}.csv',motion_rows)
    methods=[name(identity,a) for a in alphas]
    s.save(marker,dict(methods=methods,frames_per_method=sum(i['validation_frames'] for i in split(phase).values()),
        same_detections_within_model=True,current_GT_inputs=False,checkpoint_sha256=checkpoint_hash))
    return methods

def main():
    s.freeze();torch.set_num_threads(4)
    all_selections=[]
    for phase in ['validation','evaluation']:
        methods=[]
        # The warm row is context and a zero-dispatch test, never a selectable
        # replacement for the new model in this experiment.
        warm=JointModel();methods+=infer(phase,'warm',warm,[0.,1.],s.digest(s.WARM));del warm
        frozen=[]
        if phase=='evaluation':
            for seed in s.SEEDS:frozen.append(s.digest(s.OUT/'selection'/f'{seed}.json'))
        for seed in s.SEEDS:
            folder=s.OUT/'models'/f'joint_s{seed}';assert (folder/'summary.json').exists()
            checkpoint=folder/'best.pt';model,meta=load(checkpoint)
            if phase=='validation':alphas=s.ALPHAS
            else:
                choice=json.loads((s.OUT/'selection'/f'{seed}.json').read_text())
                alphas=sorted({0.,1.,choice['alpha']})
            methods+=infer(phase,f'joint_s{seed}',model,alphas,s.digest(checkpoint));del model
        results=s.evaluate(s.OUT/'tracking'/phase,split(phase),methods)
        if phase=='validation':
            for seed in s.SEEDS:
                candidates=[r for r in results if r['variant'].startswith(f'joint_s{seed}_')]
                choice=max(candidates,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],-int(r['variant'].rsplit('a',1)[1])))
                alpha=int(choice['variant'].rsplit('a',1)[1])/100
                selection=dict(seed=seed,alpha=alpha,variant=choice['variant'],validation_metrics=choice,
                    checkpoint_sha256=s.digest(s.OUT/'models'/f'joint_s{seed}'/'best.pt'),selection='Only full validation09/13; new-model alpha0..1, no warm fallback')
                s.save(s.OUT/'selection'/f'{seed}.json',selection);all_selections.append(selection)
        else:
            assert frozen==[s.digest(s.OUT/'selection'/f'{seed}.json') for seed in s.SEEDS]
            s.save(s.OUT/'tracking_checks.json',dict(full625_evaluation=True,full636_validation=True,selections_frozen_before_evaluation=True,
                same_detections_within_each_model_alpha=True,zero_head_exact_reference_all1261_frames=True,
                warm_reference_all625_exports_exact=True,no_GT_forward_inputs=True,all_3_seeds_reported=True))
    print('TRACKING EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()

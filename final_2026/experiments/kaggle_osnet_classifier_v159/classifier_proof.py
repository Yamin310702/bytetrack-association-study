"""Fresh-image proof, classifier-only change; GT never used during forward."""
from common_bounded import *
from bounded import BoundedOwn,invariants
from combined import CombinedAppearance
from cleanup import detect_cleanup
from two_workers import assert_fp32
from classifier_variant import *
import argparse,csv,gc,time

def main(args):
    device=setup(args.device);out=Path(args.out).resolve();scenes=args.scenes.split(',') if args.scenes else M['scenes'];seeds=[int(x) for x in args.seeds.split(',')];check_scope(scenes,seeds)
    methods=[method_name(arm,s) for s in seeds for arm in ['combined','no_classifier']]
    plan=freeze_plan(out,dict(phase='classifier_proof',device=args.device,scenes=scenes,seeds=seeds,methods=methods,max_frames=args.max_frames,GT_runtime=False,training=False,tuning=False,
             precision='FP32',OSNet_max_batch=64,only_change='Discard unused eval classifier after strict CPU load, before GPU transfer'))
    base.save(out/'environment.json',base.environment(device))
    model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
    rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
    enc={};info={}
    for arm in ['combined','no_classifier']:enc[arm],info[arm]=build_encoder(arm,device)
    assert info['combined']['active_state_SHA256']==info['no_classifier']['active_state_SHA256']
    base.save(out/'classifier_change.json',info);assert_fp32(model,rank,*enc.values());pool=CombinedAppearance();base.save(out/'worker_pool.json',pool.metadata)
    files=[];caches=[];streams=[];layout={};frame_checks=0;seed_checks=0;batch_calls=0;max_batch=0;start=time.monotonic()
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];fps=inp['fps'];layout[scene]={'validation_frames':N}
        own={(arm,s):BoundedOwn(scene,fps,s,rank,device) for s in seeds for arm in enc}
        for (arm,s),o in own.items():base.warm_operators(model,rank,enc[arm],o,device);assert_fp32(o.guard)
        traces={arm:EncoderTrace(e,device) for arm,e in enc.items()};rows={m:[] for m in methods};boxes=[];offsets=[0];dh=hashlib.sha256();vh=hashlib.sha256();bh=hashlib.sha256()
        try:
            for f in range(1,N+1):
                image,x,tr=base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg')
                with torch.inference_mode():
                    d,p3=detect_cleanup(model,x,tr,device);boxes.append(d.copy());offsets.append(offsets[-1]+len(d));feed_hash(dh,d)
                    vectors={}
                    for arm,e in enc.items():traces[arm].reset();vectors[arm]=pool(e,image,d.copy(),device)
                    if traces['combined'].rows!=traces['no_classifier'].rows or not np.array_equal(vectors['combined'],vectors['no_classifier']):
                        base.save(out/'FAILURE.json',dict(scene=scene,frame=f,reason='OSNet raw/input/batch or normalized descriptor mismatch'));raise AssertionError('Embedding equivalence failed.')
                    assert traces['combined'].classifier_calls==traces['no_classifier'].classifier_calls==0
                    feed_hash(vh,vectors['combined']);feed_hash(bh,traces['combined'].rows);frame_checks+=1
                    for s in seeds:
                        results={}
                        for arm in enc:
                            o=own[arm,s];final,_=o.update(f,d.copy(),vectors[arm],model,p3,tr,fps);invariants(o);results[arm]=final
                            rows[method_name(arm,s)].extend(base.export(final))
                        if exact_digest(results['combined'])!=exact_digest(results['no_classifier']) or exact_digest(state_for_equivalence(own['combined',s]))!=exact_digest(state_for_equivalence(own['no_classifier',s])):
                            base.save(out/'FAILURE.json',dict(scene=scene,frame=f,seed=s,reason='Tracking outputs or KF/alias state mismatch'));raise AssertionError('Tracking equivalence failed.')
                        seed_checks+=1
                if f==1 or f%100==0 or f==N:print('PROOF',scene,f,'/',N,'raw embeddings,batches,normalized descriptors and all seeds exact; elapsed_s',round(time.monotonic()-start),flush=True)
        finally:
            for t in traces.values():max_batch=max(max_batch,t.max_batch);batch_calls+=t.batch_calls;t.close()
        for method,rr in rows.items():
            p=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('w',newline='') as h:csv.writer(h).writerows(rr)
            base.save(p.with_suffix('.json'),dict(prediction_sha256=base.digest(p),GT_runtime=False));files.append(dict(path=str(p.relative_to(out)),sha256=base.digest(p)))
        p=out/'detections'/f'{scene}.npz';p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,boxes=np.concatenate(boxes).astype(np.float32),offsets=np.asarray(offsets,np.int64));caches.append(dict(scene=scene,path=str(p.relative_to(out)),sha256=base.digest(p),frames=N))
        streams.append(dict(scene=scene,frames=N,detection_hash=dh.hexdigest(),appearance_hash=vh.hexdigest(),batch_raw_embedding_hash=bh.hexdigest()))
        base.save(out/'input_streams.json',streams);del own,rows,boxes,traces;gc.collect()
    pool.close();assert_plan(out,plan);base.save(out/'layout.json',{'full':layout});base.save(out/'methods.json',methods)
    base.save(out/'COMPLETE.json',dict(files=files,detection_cache_files=caches,predictions_locked_before_GT=True,GT_runtime=False,exact_embedding_frame_checks=frame_checks,exact_tracking_frame_seed_checks=seed_checks,OSNet_max_batch_observed=max_batch,encoder_batch_calls_both_arms=batch_calls,unused_classifier_calls=0,precision='FP32',seconds=time.monotonic()-start))
    print('CLASSIFIER EQUIVALENCE COMPLETE:',frame_checks,'frames;',seed_checks,'frame/seed checks.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--out',required=True);p.add_argument('--scenes',default='');p.add_argument('--seeds',default=','.join(map(str,M['seeds'])));p.add_argument('--max-frames',type=int,default=0);main(p.parse_args())

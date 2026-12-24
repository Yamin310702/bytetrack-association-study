"""Fresh independent inference for both arms; this is not a speed benchmark."""
from common_bounded import *
from bounded import BoundedOwn,invariants,counts
from two_workers import assert_fp32,capture_stats
from combined import CombinedAppearance
from cleanup import detect_cleanup
import argparse,time,csv,gc

def attach_trace(own,trace):
    old=own.guard.bind
    def bind(qs):
        trace['queries']=exact_digest(qs)  # both arms have identical bounded metadata
        return old(qs)
    own.guard.bind=bind
    own.guard.register_forward_hook(lambda m,a,o:trace['scores'].append(exact_digest(o)))

def main(args):
    device=setup(args.device);out=Path(args.out).resolve();scenes=args.scenes.split(',') if args.scenes else M['scenes'];seeds=[int(s) for s in args.seeds.split(',')];check_scope(scenes,seeds)
    plan=freeze_plan(out,dict(phase='functional_equivalence',device=args.device,mode='fresh',scenes=scenes,seeds=seeds,max_frames=args.max_frames,methods=[f'{arm}_s{s}' for s in seeds for arm in ['bounded','combined']],GT_runtime=False,training=False,tuning=False,
        required='Independent fresh detector/OSNet forward in each arm. Exact prepared detector input, detections, P3, OSNet input batches/embeddings/descriptors, motion inputs/outputs, association inputs/outputs, complete queries, live KF/track/alias state and final outputs. Stop at first difference.',
        precision='Frozen FP32, no AMP/TF32; OSNet batch ceiling64 and original tails/order. Original crop/preprocess functions in two CPU threads; ordered results; max one frame in flight. Existing CUDA cleanup enabled only in combined:release detector capture/auxiliary outputs/completed OSNet batches; keep six P3 maps. No pinning/nonblocking copy.'))
    base.save(out/'environment.json',base.environment(device))
    preprocessor=CombinedAppearance();base.save(out/'worker_pool.json',preprocessor.metadata)
    nets={};nn_trace={};motion_trace={};rank_trace=[]
    rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
    own_trace={};files=[];checks=[];layout={};start=time.monotonic();total=0;max_batch=0;batch_calls=0
    for arm in ['bounded','combined']:
        model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
        enc=base.encoder.build().to(device).eval().requires_grad_(False);assert_fp32(model,enc,rank)
        nets[arm]=(model,enc);nn_trace[arm]=[];motion_trace[arm]=[]
    def nn_pre(arm,name):
        def hook(m,a):
            nonlocal max_batch,batch_calls
            nn_trace[arm].append((name,'in',exact_digest(a)))
            if name=='OSNet':
                n=a[0].shape[0];assert 1<=n<=64;max_batch=max(max_batch,n);batch_calls+=1
        return hook
    def nn_post(arm,name):
        return lambda m,a,o:nn_trace[arm].append((name,'out',exact_digest(o)))
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];layout[scene]={'validation_frames':N};fps=inp['fps'];own={};hooks=[]
        for arm,(model,enc) in nets.items():
            for seed in seeds:
                q=BoundedOwn(scene,fps,seed,rank,device);base.warm_operators(model,rank,enc,q,device);assert_fp32(q.guard)
                own[arm,seed]=q;own_trace[arm,seed]={};attach_trace(q,own_trace[arm,seed])
            hooks.extend([model.detector.register_forward_pre_hook(nn_pre(arm,'YOLO')),enc.register_forward_pre_hook(nn_pre(arm,'OSNet')),enc.register_forward_hook(nn_post(arm,'OSNet'))])
            original=model.motion_from_p3
            def traced(*a,_original=original,_arm=arm,**kw):
                before=exact_digest([a,kw]);result=_original(*a,**kw)
                motion_trace[_arm].append((before,exact_digest(result)));return result
            model.motion_from_p3=traced
        hooks.extend([rank.register_forward_pre_hook(lambda m,a:rank_trace.append(('in',exact_digest(a)))),rank.register_forward_hook(lambda m,a,o:rank_trace.append(('out',exact_digest(o))))])
        rows={(arm,seed):[] for arm,seed in own}
        for f in range(1,N+1):
            image,x,tr=base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg');streams={}
            with torch.inference_mode():
                for arm,(model,enc) in nets.items():
                    nn_trace[arm].clear();motion_trace[arm].clear()
                    detect=base.detect if arm=='bounded' else detect_cleanup;appearance=base.appearance if arm=='bounded' else preprocessor
                    d,feature=detect(model,x,tr,device);v=appearance(enc,image,d,device)
                    streams[arm]=(d,feature,v)
                same_streams=all(exact_digest(streams['bounded'][i])==exact_digest(streams['combined'][i]) for i in range(3))
                if not same_streams or nn_trace['bounded']!=nn_trace['combined']:
                    base.save(out/'FAILURE.json',dict(scene=scene,frame=f,reason='Detection/P3/appearance input or output mismatch',streams_exact=same_streams));raise AssertionError('Fresh inference is not bit-exact. Stop.')
                assert nets['combined'][0].features is None and len(nets['bounded'][0].features)==3
                for seed in seeds:
                    result={};state={}
                    for arm,(model,enc) in nets.items():
                        rank_trace.clear();motion_trace[arm].clear();trace=own_trace[arm,seed];trace.clear();trace['scores']=[]
                        d,feature,v=streams[arm];a,_=own[arm,seed].update(f,d,v,model,feature,tr,fps);invariants(own[arm,seed])
                        result[arm]=a.copy();state[arm]=dict(query=trace.copy(),rank=list(rank_trace),motion=list(motion_trace[arm]),live=exact_digest(state_for_equivalence(own[arm,seed])))
                    if not np.array_equal(result['bounded'],result['combined']) or state['bounded']!=state['combined']:
                        base.save(out/'FAILURE.json',dict(scene=scene,frame=f,seed=seed,outputs_equal=bool(np.array_equal(result['bounded'],result['combined'])),state=state));raise AssertionError('Tracking equivalence failed. Stop.')
                    total+=1
                    for arm in ['bounded','combined']:rows[arm,seed].extend(base.export(result[arm]))
            if f==1 or f%100==0 or f==N:print('VERIFY',scene,f,'/',N,'independent fresh inputs + all seeds exact; elapsed_s',round(time.monotonic()-start),flush=True)
        for hook in hooks:hook.remove()
        # Unwrap the motion tracer before the next scene's warmup.
        for arm,(model,enc) in nets.items():
            model.motion_from_p3=model.__class__.motion_from_p3.__get__(model,model.__class__)
        for (arm,seed),rr in rows.items():
            method=f'{arm}_s{seed}';p=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('w',newline='') as h:csv.writer(h).writerows(rr)
            digest=base.digest(p);base.save(p.with_suffix('.json'),dict(prediction_sha256=digest,GT_runtime=False));files.append(dict(path=str(p.relative_to(out)),sha256=digest))
            checks.append(dict(scene=scene,arm=arm,seed=seed,frames=N,all_inference_and_tracking_exact=True,**counts(own[arm,seed]),**capture_stats(nets[arm][0])))
        base.write(out/'equivalence_checks.csv',checks);del own,rows,streams;gc.collect()
    preprocessor.close();assert_plan(out,plan);base.save(out/'layout.json',{'full':layout});base.save(out/'methods.json',plan['methods'])
    base.save(out/'COMPLETE.json',dict(files=files,predictions_locked_before_GT=True,equivalence_passed=True,per_frame_seed_checks=total,all_model_inputs_exact=True,all_outputs_exact=True,independent_fresh_detections_P3_OSNet_exact=True,OSNet_max_batch_observed=max_batch,OSNet_batch_calls_both_arms=batch_calls,precision='FP32',CPU_preprocessing_workers=2,CUDA_cleanup=True,original_functions_unchanged=True,detection_order_exact=True,GT_runtime=False,seconds=time.monotonic()-start))
    print('EQUIVALENCE PASSED:',total,'frame/seed comparisons; observed max OSNet batch',max_batch,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--out',required=True);p.add_argument('--seeds',default=','.join(map(str,M['seeds'])));p.add_argument('--scenes',default='');p.add_argument('--max-frames',type=int,default=0);main(p.parse_args())

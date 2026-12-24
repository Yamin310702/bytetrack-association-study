"""Independent fresh-inference timing/memory pass, gated by exact functional proof."""
from common_bounded import *
from bounded import BoundedOwn,invariants,counts
from two_workers import assert_fp32,capture_stats,host_info,rss_highwater_bytes
from combined import CombinedAppearance,PAIR_ORDER
from cleanup import detect_cleanup
from state_memory import measure
import argparse,time,csv,gc,datetime
import psutil

def main(args):
    assert PAIR_ORDER[args.pair-1][args.position-1]==args.arm,'Run order differs from fixed balanced protocol.'
    device=setup(args.device);out=Path(args.out).resolve();proof=Path(args.proof).resolve()
    done=json.loads((proof/'COMPLETE.json').read_text());pp=json.loads((proof/'STARTED.json').read_text());layout=json.loads((proof/'layout.json').read_text())['full']
    assert done['CUDA_cleanup'] and done['CPU_preprocessing_workers']==2 and done['original_functions_unchanged'] and done['detection_order_exact']
    assert done['equivalence_passed'] and done['all_model_inputs_exact'] and done['all_outputs_exact'] and done['independent_fresh_detections_P3_OSNet_exact']
    assert pp['device']==args.device and pp['mode']=='fresh','Fresh-device proof is required before performance measurement.'
    assert base.digest(proof/'STARTED.json')==json.loads((proof/'plan_lock.json').read_text())['sha256']
    scenes=args.scenes.split(',') if args.scenes else M['scenes'];check_scope(scenes,[args.seed]);assert args.seed in pp['seeds']
    for inp in M['inputs']:
        if inp['scene'] in scenes:
            N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];assert layout[inp['scene']]['validation_frames']>=N
    for r in done['files']:assert base.digest(proof/r['path'])==r['sha256']
    method=f'{args.arm}_s{args.seed}'
    plan=freeze_plan(out,dict(phase='performance',pair_index=args.pair,order_position=args.position,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),device=args.device,mode='fresh',scenes=scenes,seeds=[args.seed],methods=[method],arm=args.arm,max_frames=args.max_frames,warmup=args.warmup,
        proof=str(proof),proof_complete_sha256=base.digest(proof/'COMPLETE.json'),GT_runtime=False,training=False,tuning=False,
        change='Baseline is original bounded V138. Combined uses original encoder.crop/preprocess in two ordered CPU threads plus existing CUDA lifetime cleanup:release model.features after unchanged P3 clone,auxiliary raw/NMS outputs after original consumers,and completed OSNet batches. All six P3 maps,weights,FP32 math,batch64/tails,thresholds/lifecycle unchanged. Pool startup/shutdown excluded; submission/queue/wait/collection included. No profiling or empty_cache.',
        timing='Independent subprocess per arm/seed. Fresh YOLO+NMS and OSNet every frame. Explicit CUDA synchronization; full pipeline and tracking-only timers include compaction. Model loading/operator warmup, exports, equivalence checking and recursive memory samples excluded. First warmup frames/scene excluded from timing only.',
        memory='Sample per-frame endpoints f1/every100/last: de-duplicated retained online CPU and CUDA state excludes model modules, input caches, predictions and audit/timing logs; includes current query, aliases, six P3 maps and counters. CPU RSS sampled. CUDA allocated/reserved allocator peaks per scene after warmup include model/tensor allocations. These boundaries differ; do not mix them.'))
    base.save(out/'environment.json',base.environment(device))
    preprocessor=CombinedAppearance() if args.arm=='combined' else None
    base.save(out/'worker_pool.json',preprocessor.metadata if preprocessor else dict(workers=0,mode='original main-thread sequential',**host_info()))
    model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
    rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
    enc=base.encoder.build().to(device).eval().requires_grad_(False)
    files=[];timing=[];memory=[];layout_out={};input_streams=[];start=time.monotonic()
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];assert N>args.warmup
        fps=inp['fps'];layout_out[scene]={'validation_frames':N}
        own=BoundedOwn(scene,fps,args.seed,rank,device);base.warm_operators(model,rank,enc,own,device)
        assert_fp32(model,rank,enc,own.guard)
        detect=base.detect if args.arm=='bounded' else detect_cleanup
        appearance=base.appearance if args.arm=='bounded' else preprocessor
        inventory=base.module_inventory(model,rank,enc,own);assert all(r['all_frozen'] and r['devices']==[str(device)] for r in inventory)
        base.save(out/f'device_{scene}.json',inventory)
        gc.collect()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        rows=[];dh=hashlib.sha256();vh=hashlib.sha256()
        for f in range(1,N+1):
            base.sync(device);begin=time.perf_counter_ns()
            (image,x,tr),prep_ms=base.timed(device,lambda:base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg'))
            with torch.inference_mode():
                (d,feature),det_ms=base.timed(device,lambda:detect(model,x,tr,device))
                v,app_ms=base.timed(device,lambda:appearance(enc,image,d,device))
                (final,parts),tracking_ms=base.timed(device,lambda:own.update(f,d,v,model,feature,tr,fps))
            base.sync(device);pipeline_ms=(time.perf_counter_ns()-begin)/1e6
            rows.extend(base.export(final))
            feed_hash(dh,d);feed_hash(vh,v)
            timing.append(dict(method=method,arm=args.arm,seed=args.seed,scene=scene,frame=f,in_summary=f>args.warmup,detections=len(d),prep_ms=prep_ms,YOLO_NMS_ms=det_ms,OSNet_ms=app_ms,tracking_only_ms=tracking_ms,pipeline_wall_ms=pipeline_ms,retention_ms=parts.get('retention_ms',0.),motion_ms=parts['motion_ms'],raw_tracker_ms=parts['raw_tracker_ms'],relink_ms=parts['relink_ms']))
            if f==1 or f%100==0 or f==N:
                invariants(own)
                sample=dict(method=method,arm=args.arm,seed=args.seed,scene=scene,frame=f,**measure(own),**counts(own),**capture_stats(model),CUDA_current_allocated_bytes=torch.cuda.memory_allocated(device) if device.type=='cuda' else 0,CUDA_current_reserved_bytes=torch.cuda.memory_reserved(device) if device.type=='cuda' else 0,RSS_sample_bytes=psutil.Process().memory_info().rss,process_lifetime_RSS_highwater_bytes=rss_highwater_bytes(),
                    CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0)
                memory.append(sample)
                print('BENCH',args.arm,scene,f,'/',N,'elapsed_s',round(time.monotonic()-start),flush=True)
        file=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('w',newline='') as h:csv.writer(h).writerows(rows)
        ref=proof/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';expected=np.loadtxt(ref,delimiter=',',ndmin=2);expected=expected[expected[:,0]<=N]
        actual=np.asarray(rows,float).reshape(-1,10)
        if not np.array_equal(actual,expected):
            base.save(out/'FAILURE.json',dict(scene=scene,method=method,reason='Performance pass outputs differ from functional proof. Stop; do not report savings as accepted.'))
            raise AssertionError(f'Output mismatch: {method}, {scene}')
        h=base.digest(file);base.save(file.with_suffix('.json'),dict(prediction_sha256=h,GT_runtime=False));files.append(dict(path=str(file.relative_to(out)),sha256=h))
        input_streams.append(dict(scene=scene,method=method,det_hash=dh.hexdigest(),appearance_hash=vh.hexdigest(),frames=N))
        base.write(out/'timing_trace.csv',timing);base.write(out/'memory_samples.csv',memory);base.save(out/'input_streams.json',input_streams)
        del own;gc.collect()
    if preprocessor is not None:preprocessor.close()
    assert_plan(out,plan);base.save(out/'layout.json',{'full':layout_out});base.save(out/'methods.json',[method])
    base.save(out/'COMPLETE.json',dict(files=files,predictions_locked_before_GT=True,all_outputs_exact_to_proof=True,equivalence_proof_sha256=base.digest(proof/'COMPLETE.json'),GT_runtime=False,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),process_lifetime_RSS_highwater_bytes_at_exit=rss_highwater_bytes(),seconds=time.monotonic()-start))
    print('PERFORMANCE PASS COMPLETE:',args.arm,out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--out',required=True);p.add_argument('--proof',required=True);p.add_argument('--arm',choices=['bounded','combined'],required=True);p.add_argument('--seed',type=int,default=M['primary_seed']);p.add_argument('--scenes',default='');p.add_argument('--max-frames',type=int,default=0);p.add_argument('--pair',type=int,choices=[1,2,3,4],required=True);p.add_argument('--position',type=int,choices=[1,2],required=True);p.add_argument('--warmup',type=int,default=10);main(p.parse_args())

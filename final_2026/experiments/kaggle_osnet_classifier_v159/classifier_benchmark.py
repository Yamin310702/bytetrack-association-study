"""Independent Combined/no-classifier fresh inference pass; no proof instrumentation."""
from common_bounded import *
from bounded import BoundedOwn,invariants,online_state
from combined import CombinedAppearance
from cleanup import detect_cleanup
from two_workers import assert_fp32,rss_highwater_bytes
from memory_measure import measure_state
from classifier_variant import *
import argparse,csv,datetime,gc,time,psutil

def main(args):
    assert PAIR_ORDER[args.pair-1][args.position-1]==args.arm
    device=setup(args.device);out=Path(args.out).resolve();proof=Path(args.proof).resolve()
    pp=json.loads((proof/'STARTED.json').read_text());pd=json.loads((proof/'COMPLETE.json').read_text());assert_plan(proof,pp)
    assert (proof/'EVALUATION_COMPLETE.json').exists() and pd['predictions_locked_before_GT'] and pp['device']==args.device
    scenes=args.scenes.split(',') if args.scenes else M['scenes'];check_scope(scenes,[args.seed]);assert args.seed in pp['seeds']
    for r in pd['files']+pd['detection_cache_files']:assert base.digest(proof/r['path'])==r['sha256']
    method=method_name(args.arm,args.seed);layout_proof=json.loads((proof/'layout.json').read_text())['full']
    plan=freeze_plan(out,dict(phase='classifier_performance',device=args.device,mode='fresh',scenes=scenes,seeds=[args.seed],methods=[method],arm=args.arm,max_frames=args.max_frames,warmup=args.warmup,pair_index=args.pair,order_position=args.position,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),proof_complete_SHA256=base.digest(proof/'COMPLETE.json'),GT_runtime=False,training=False,tuning=False,
        only_change='OSNet unused eval classifier removed after strict CPU checkpoint load, before GPU transfer' if args.arm=='no_classifier' else 'Combined V138 unchanged',
        timing='Same synchronized fresh full pipeline and required components. Image prep,transfers,YOLO,NMS,OSNet,motion/tracking,worker queue/wait/collection and cleanup included. Startup,warmup,hashes,equality,exports,logs,memory inspection and GT excluded. First warmup frames per scene excluded only from latency summary.',
        memory='Independent process; baseline includes unused classifier GPU parameters,candidate never loads them to GPU. No CPU offload. Same FP32,batch64/tails and original allocator behavior; no empty_cache. CUDA peaks reset after warmup,include all inference frames. RSS/OS lifetime highwater reported separately. Canonical CPU cache/shared harness included equally.'))
    base.save(out/'environment.json',base.environment(device))
    model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
    rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
    enc,change=build_encoder(args.arm,device);base.save(out/'classifier_change.json',change)
    pool=CombinedAppearance();base.save(out/'worker_pool.json',pool.metadata);assert_fp32(model,rank,enc)
    reference_changes=json.loads((proof/'classifier_change.json').read_text());assert change==reference_changes[args.arm]
    inputs_proof={r['scene']:r for r in json.loads((proof/'input_streams.json').read_text())}
    files=[];times=[];samples=[];streams=[];layout={};start=time.monotonic()
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];assert args.warmup<N<=layout_proof[scene]['validation_frames'];fps=inp['fps'];layout[scene]={'validation_frames':N}
        with np.load(proof/'detections'/f'{scene}.npz') as z:cache={k:z[k].copy() for k in ['boxes','offsets']}
        own=BoundedOwn(scene,fps,args.seed,rank,device);base.warm_operators(model,rank,enc,own,device);assert_fp32(own.guard)
        inventory=base.module_inventory(model,rank,enc,own);assert all(x['devices']==[str(device)] and x['all_frozen'] for x in inventory)
        base.save(out/f'device_{scene}.json',inventory);gc.collect()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        rows=[];dh=hashlib.sha256();vh=hashlib.sha256()
        for f in range(1,N+1):
            a,b=cache['offsets'][f-1:f+1];canonical=cache['boxes'][a:b]
            base.sync(device);begin=time.perf_counter_ns()
            (image,x,tr),prep_ms=base.timed(device,lambda:base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg'))
            with torch.inference_mode():
                (d,p3),det_ms=base.timed(device,lambda:detect_cleanup(model,x,tr,device))
                v,app_ms=base.timed(device,lambda:pool(enc,image,d,device))
                (final,parts),track_ms=base.timed(device,lambda:own.update(f,d,v,model,p3,tr,fps))
            base.sync(device);pipeline_ms=(time.perf_counter_ns()-begin)/1e6
            if not np.array_equal(d,canonical):
                base.save(out/'FAILURE.json',dict(scene=scene,frame=f,reason='Fresh detections differ from proof'));raise AssertionError('Detection mismatch.')
            feed_hash(dh,d);feed_hash(vh,v);rows.extend(base.export(final))
            times.append(dict(method=method,arm=args.arm,seed=args.seed,scene=scene,frame=f,in_summary=f>args.warmup,detections=len(d),prep_ms=prep_ms,YOLO_NMS_ms=det_ms,OSNet_ms=app_ms,tracking_update_ms=track_ms,pipeline_wall_ms=pipeline_ms,motion_ms=parts['motion_ms'],raw_tracker_ms=parts['raw_tracker_ms'],relink_ms=parts['relink_ms'],retention_ms=parts.get('retention_ms',0.)))
            if f==1 or f%100==0 or f==N:
                invariants(own);samples.append(dict(method=method,arm=args.arm,seed=args.seed,scene=scene,frame=f,**measure_state(online_state(own)),RSS_sample_bytes=psutil.Process().memory_info().rss,process_lifetime_RSS_highwater_bytes=rss_highwater_bytes(),CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0))
                print('BENCH',args.arm,scene,f,'/',N,'elapsed_s',round(time.monotonic()-start),flush=True)
        p=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w',newline='') as h:csv.writer(h).writerows(rows)
        refpath=proof/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt'
        # Require the same complete/prefix frame count; no partial performance run accepted.
        assert N==layout_proof[scene]['validation_frames']
        if base.digest(p)!=base.digest(refpath) or dh.hexdigest()!=inputs_proof[scene]['detection_hash'] or vh.hexdigest()!=inputs_proof[scene]['appearance_hash']:
            base.save(out/'FAILURE.json',dict(scene=scene,reason='Output/detection/appearance stream differs from exact proof'));raise AssertionError('Reference reproduction failed.')
        base.save(p.with_suffix('.json'),dict(prediction_sha256=base.digest(p),GT_runtime=False));files.append(dict(path=str(p.relative_to(out)),sha256=base.digest(p)))
        streams.append(dict(scene=scene,frames=N,detection_hash=dh.hexdigest(),appearance_hash=vh.hexdigest()))
        base.write(out/'timing_trace.csv',times);base.write(out/'memory_samples.csv',samples);base.save(out/'input_streams.json',streams)
        del own,rows,cache;gc.collect()
    pool.close();assert_plan(out,plan);base.save(out/'methods.json',[method]);base.save(out/'layout.json',{'full':layout})
    base.save(out/'COMPLETE.json',dict(files=files,predictions_locked_before_GT=True,GT_runtime=False,all_fresh_detections_and_appearance_exact=True,all_outputs_exact_to_proof=True,proof_complete_SHA256=base.digest(proof/'COMPLETE.json'),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),process_lifetime_RSS_highwater_bytes_at_exit=rss_highwater_bytes(),seconds=time.monotonic()-start))
    print('CLASSIFIER PERFORMANCE COMPLETE:',args.arm,out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--out',required=True);p.add_argument('--proof',required=True);p.add_argument('--arm',choices=['combined','no_classifier'],required=True);p.add_argument('--seed',type=int,default=M['primary_seed']);p.add_argument('--scenes',default='');p.add_argument('--max-frames',type=int,default=0);p.add_argument('--warmup',type=int,default=10);p.add_argument('--pair',type=int,choices=[1,2,3,4],required=True);p.add_argument('--position',type=int,choices=[1,2],required=True);main(p.parse_args())

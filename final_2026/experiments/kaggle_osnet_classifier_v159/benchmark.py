"""Final isolated fresh-input performance pass, with exact canonical detections."""
from common_bounded import *
from bounded import BoundedOwn,invariants,online_state
from combined import CombinedAppearance
from cleanup import detect_cleanup
from two_workers import assert_fp32,host_info,rss_highwater_bytes
from memory_measure import measure_state
from official_adapter import *
import argparse,time,csv,gc,datetime,psutil

def main(args):
    assert PAIR_ORDER[args.pair-1][args.position-1]==args.arm
    device=setup(args.device);out=Path(args.out).resolve();ref=Path(args.reference).resolve()
    rp=json.loads((ref/'STARTED.json').read_text());rd=json.loads((ref/'COMPLETE.json').read_text());assert_plan(ref,rp)
    assert rd['predictions_locked_before_GT'] and rd['shared_detector_weights'] and rp['device']==args.device
    assert (ref/'EVALUATION_COMPLETE.json').exists(),'Evaluate/lock reference accuracy and position metrics first.'
    scenes=args.scenes.split(',') if args.scenes else M['scenes'];check_scope(scenes,[args.seed]);assert args.seed in rp['seeds']
    for f in rd['files']+rd['detection_cache_files']:assert base.digest(ref/f['path'])==f['sha256']
    layout_ref=json.loads((ref/'layout.json').read_text())['full'];method=method_name(args.arm,args.seed)
    plan=freeze_plan(out,dict(phase='performance',device=args.device,mode='fresh',scenes=scenes,seeds=[args.seed],methods=[method],arm=args.arm,max_frames=args.max_frames,warmup=args.warmup,pair_index=args.pair,order_position=args.position,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),official_commit=M['official'],official_config=OFFICIAL_CONFIG,official_vendor=vendor_fingerprint(),reference_complete_sha256=base.digest(ref/'COMPLETE.json'),GT_runtime=False,training=False,tuning=False,
        timing='Fresh independent method process; full pipeline includes image prep,YOLO/NMS,required appearance/motion/tracking and transfers. Existing CUDA synchronization; queue/cleanup included. Operator/pool init,warmup,hashing,equality checks,exports,logs,memory sampling and GT evaluation excluded. First10/scene excluded only from latency summaries.',
        memory='Official loads ONLY shared YOLO detector on GPU,not V138 motion/ranker/OSNet. Combined loads all required modules. Peak allocated/reserved reset after method-specific warmup per scene; include every inference frame. RSS sampled;OS lifetime highwater includes startup,warmup/cache/logs/exports. Retained non-model state excludes models/input cache/logs,includes official removed tracks and Combined maps/aliases.',
        identical_inputs='Each independently fresh YOLO frame must exactly equal the locked canonical frame,checked outside timers. Both trackers receive exact same values;no mismatching trial accepted. CPU canonical cache loaded outside timers and charged equally to both process RSS. No GT/motion diagnostics in performance loop.'))
    base.save(out/'environment.json',base.environment(device))
    if args.arm=='official':
        detector=load_detector_only(device);model=rank=enc=pool=None;assert_fp32(detector)
    else:
        detector=None;model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
        rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
        enc=base.encoder.build().to(device).eval().requires_grad_(False);pool=CombinedAppearance();assert_fp32(model,rank,enc)
    base.save(out/'worker_pool.json',pool.metadata if pool else dict(workers=0,**host_info()))
    layout={};files=[];times=[];memory=[];streams=[];start=time.monotonic()
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];assert args.warmup<N<=layout_ref[scene]['validation_frames'];fps=inp['fps'];layout[scene]={'validation_frames':N}
        with np.load(ref/'detections'/f'{scene}.npz') as z:cache={k:z[k].copy() for k in ['boxes','offsets']}
        if args.arm=='official':
            tracker=new_official(fps);own=None;warm_detector(detector,device)
            inventory=[dict(name='YOLO_detector_only',devices=sorted({str(p.device) for p in detector.parameters()}),parameters=sum(p.numel() for p in detector.parameters()),all_frozen=not any(p.requires_grad for p in detector.parameters()))]
        else:
            tracker=None;own=BoundedOwn(scene,fps,args.seed,rank,device);base.warm_operators(model,rank,enc,own,device);assert_fp32(own.guard)
            inventory=base.module_inventory(model,rank,enc,own)
        assert all(x['all_frozen'] and x['devices']==[str(device)] for x in inventory);base.save(out/f'device_{scene}.json',inventory)
        gc.collect()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        rows=[];dh=hashlib.sha256();vh=hashlib.sha256()
        for f in range(1,N+1):
            a,b=cache['offsets'][f-1:f+1];canonical=cache['boxes'][a:b]
            base.sync(device);begin=time.perf_counter_ns()
            (image,x,tr),prep_ms=base.timed(device,lambda:base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg'))
            with torch.inference_mode():
                if args.arm=='official':
                    d,det_ms=base.timed(device,lambda:detect_official(detector,x,tr,device))
                    final,track_ms=base.timed(device,lambda:official_step(tracker,d,tr));v=None;app_ms=0.;parts=dict(motion_ms=0.,raw_tracker_ms=track_ms,relink_ms=0.,retention_ms=0.)
                else:
                    (d,p3),det_ms=base.timed(device,lambda:detect_cleanup(model,x,tr,device))
                    v,app_ms=base.timed(device,lambda:pool(enc,image,d,device))
                    (final,parts),track_ms=base.timed(device,lambda:own.update(f,d,v,model,p3,tr,fps))
            base.sync(device);pipeline_ms=(time.perf_counter_ns()-begin)/1e6
            if not np.array_equal(d,canonical):
                base.save(out/'FAILURE.json',dict(scene=scene,frame=f,reason='Fresh detections do not match canonical reference.'));raise AssertionError('Input mismatch; stop.')
            feed_hash(dh,d)
            if v is not None:feed_hash(vh,v)
            rows.extend(official_export(f,final) if own is None else base.export(final))
            times.append(dict(method=method,arm=args.arm,seed=args.seed,scene=scene,frame=f,in_summary=f>args.warmup,detections=len(d),prep_ms=prep_ms,YOLO_NMS_ms=det_ms,OSNet_ms=app_ms,tracking_update_ms=track_ms,pipeline_wall_ms=pipeline_ms,motion_ms=parts['motion_ms'],raw_tracker_ms=parts['raw_tracker_ms'],relink_ms=parts['relink_ms'],retention_ms=parts.get('retention_ms',0.)))
            if f==1 or f%100==0 or f==N:
                if own is not None:invariants(own)
                state={'official_tracker':tracker} if own is None else online_state(own)
                memory.append(dict(method=method,arm=args.arm,seed=args.seed,scene=scene,frame=f,**measure_state(state),RSS_sample_bytes=psutil.Process().memory_info().rss,process_lifetime_RSS_highwater_bytes=rss_highwater_bytes(),CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0))
                print('BENCH',args.arm,scene,f,'/',N,'elapsed_s',round(time.monotonic()-start),flush=True)
        p=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w',newline='') as h:csv.writer(h).writerows(rows)
        expected=np.loadtxt(ref/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt',delimiter=',',ndmin=2);expected=expected[expected[:,0]<=N]
        if not np.array_equal(np.asarray(rows,float).reshape(-1,10),expected):
            base.save(out/'FAILURE.json',dict(scene=scene,method=method,reason='Outputs differ from frozen reference.'));raise AssertionError('Output drift; stop.')
        digest=base.digest(p);base.save(p.with_suffix('.json'),dict(prediction_sha256=digest,GT_runtime=False));files.append(dict(path=str(p.relative_to(out)),sha256=digest))
        streams.append(dict(scene=scene,frames=N,detection_hash=dh.hexdigest(),appearance_hash=vh.hexdigest() if own is not None else None))
        base.write(out/'timing_trace.csv',times);base.write(out/'memory_samples.csv',memory);base.save(out/'input_streams.json',streams)
        del own,tracker,rows,cache;gc.collect()
    if pool is not None:pool.close()
    assert_plan(out,plan);assert vendor_fingerprint()==plan['official_vendor'];base.save(out/'layout.json',{'full':layout});base.save(out/'methods.json',[method])
    base.save(out/'COMPLETE.json',dict(files=files,predictions_locked_before_GT=True,all_fresh_detections_exact_to_reference=True,all_outputs_exact_to_reference=True,reference_complete_sha256=base.digest(ref/'COMPLETE.json'),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),process_lifetime_RSS_highwater_bytes_at_exit=rss_highwater_bytes(),GT_runtime=False,seconds=time.monotonic()-start))
    print('PERFORMANCE COMPLETE:',args.arm,out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--out',required=True);p.add_argument('--reference',required=True);p.add_argument('--arm',choices=['official','combined'],required=True);p.add_argument('--seed',type=int,default=M['primary_seed']);p.add_argument('--scenes',default='');p.add_argument('--max-frames',type=int,default=0);p.add_argument('--warmup',type=int,default=10);p.add_argument('--pair',type=int,choices=[1,2,3,4],required=True);p.add_argument('--position',type=int,choices=[1,2],required=True);main(p.parse_args())

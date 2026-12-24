"""GT-free reference: identical fresh YOLO boxes, frozen trackers, motion logs."""
from common_bounded import *
from bounded import BoundedOwn,invariants
from combined import CombinedAppearance
from cleanup import detect_cleanup
from two_workers import assert_fp32
from official_adapter import *
from motion_diagnostic import OfficialDiagnostic,CombinedDiagnostic
import argparse,csv,time,gc

def main(args):
    device=setup(args.device);out=Path(args.out).resolve();scenes=args.scenes.split(',') if args.scenes else M['scenes'];seeds=[int(s) for s in args.seeds.split(',')];check_scope(scenes,seeds)
    methods=['Official_ByteTrack']+[method_name('combined',s) for s in seeds]
    plan=freeze_plan(out,dict(phase='reference',device=args.device,mode='fresh',scenes=scenes,seeds=seeds,methods=methods,max_frames=args.max_frames,official_commit=M['official'],official_config=OFFICIAL_CONFIG,official_vendor=vendor_fingerprint(),GT_runtime=False,training=False,tuning=False,
        detector='Same frozen YOLO trunk weights,FP32,640 letterbox,NMSconf.1/IoU.7/person/max1000; official detector-only adapter omits unused V138 feature captures/motion head.',
        motion='Diagnostic only. Official logs actual multi_predict once. Combined reconstructs read-only prior from copied KF plus actual motion centres and verifies at matching callbacks. Current visual motion is pre-association,not a blind forecast. GT evaluated only after forward locks.'))
    base.save(out/'environment.json',base.environment(device))
    official_detector=load_detector_only(device)
    model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
    rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
    enc=base.encoder.build().to(device).eval().requires_grad_(False);assert_fp32(official_detector,model,rank,enc)
    h1=detector_state_digest(official_detector);h2=detector_state_digest(model.detector);assert h1==h2
    base.save(out/'detector_states.json',dict(official=h1,combined=h2,identical=True))
    pool=CombinedAppearance();base.save(out/'worker_pool.json',pool.metadata)
    files=[];cache_files=[];layout={};priors=[];inputs=[];checked=0;source_checks=0;max_batch=0;batch_calls=0;start=time.monotonic()
    def enc_check(m,a):
        nonlocal max_batch,batch_calls
        n=a[0].shape[0];assert 1<=n<=64 and a[0].dtype==torch.float32 and a[0].device==device
        max_batch=max(max_batch,n);batch_calls+=1
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];fps=inp['fps'];layout[scene]={'validation_frames':N}
        official=new_official(fps);od=OfficialDiagnostic(official,'Official_ByteTrack',scene,fps)
        own={s:BoundedOwn(scene,fps,s,rank,device) for s in seeds}
        warm_detector(official_detector,device)
        for o in own.values():base.warm_operators(model,rank,enc,o,device);assert_fp32(o.guard)
        diagnostics={s:CombinedDiagnostic(o,method_name('combined',s),scene,fps) for s,o in own.items()}
        hook=enc.register_forward_pre_hook(enc_check);rows={m:[] for m in methods};boxes=[];offsets=[0];dh=hashlib.sha256();vh=hashlib.sha256()
        try:
            for f in range(1,N+1):
                image,x,tr=base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg')
                with torch.inference_mode():
                    d1=detect_official(official_detector,x,tr,device);d2,p3=detect_cleanup(model,x,tr,device)
                    if not np.array_equal(d1,d2):
                        base.save(out/'FAILURE.json',dict(scene=scene,frame=f,reason='Fresh official-detector and Combined detector outputs differ. Stop; no identical-input claim.'));raise AssertionError('YOLO detections differ.')
                    d=d1.copy();boxes.append(d.copy());offsets.append(offsets[-1]+len(d));feed_hash(dh,d);checked+=1
                    od.before(f);targets=official_step(official,d,tr);rows['Official_ByteTrack'].extend(official_export(f,targets))
                    v=pool(enc,image,d.copy(),device);feed_hash(vh,v)
                    for seed,o in own.items():
                        final,_=o.update(f,d.copy(),v,model,p3,tr,fps);diagnostics[seed].after(f);invariants(o);rows[method_name('combined',seed)].extend(base.export(final));source_checks+=1
                if f==1 or f%100==0 or f==N:print('REFERENCE',scene,f,'/',N,'fresh YOLO exact; all frozen trackers advanced; elapsed_s',round(time.monotonic()-start),flush=True)
        finally:
            od.close();hook.remove()
            for diag in diagnostics.values():diag.close()
        priors.extend(od.rows)
        for diag in diagnostics.values():priors.extend(diag.rows)
        for method,rr in rows.items():
            p=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('w',newline='') as h:csv.writer(h).writerows(rr)
            digest=base.digest(p);base.save(p.with_suffix('.json'),dict(prediction_sha256=digest,GT_runtime=False));files.append(dict(path=str(p.relative_to(out)),sha256=digest))
        cache=out/'detections'/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,boxes=np.concatenate(boxes,axis=0).astype(np.float32),offsets=np.asarray(offsets,np.int64))
        cache_files.append(dict(scene=scene,path=str(cache.relative_to(out)),sha256=base.digest(cache),frames=N))
        inputs.append(dict(scene=scene,frames=N,detection_hash=dh.hexdigest(),Combined_appearance_hash=vh.hexdigest()))
        base.write(out/'motion_priors.csv',priors);base.save(out/'input_streams.json',inputs)
        base.save(out/f'motion_checks_{scene}.json',dict(official_actual_prior_rows=len(od.rows),combined_readonly_rows={str(s):len(x.rows) for s,x in diagnostics.items()},combined_actual_matching_checks={str(s):x.checked for s,x in diagnostics.items()},GT_runtime=False))
        del own,official,diagnostics,od,rows,boxes;gc.collect()
    pool.close();assert_plan(out,plan);assert vendor_fingerprint()==plan['official_vendor']
    base.save(out/'layout.json',{'full':layout});base.save(out/'methods.json',methods)
    base.save(out/'COMPLETE.json',dict(files=files,detection_cache_files=cache_files,predictions_locked_before_GT=True,GT_runtime=False,identical_fresh_YOLO_frames=checked,Combined_frame_seed_checks=source_checks,shared_detector_weights=True,OSNet_max_batch_observed=max_batch,OSNet_batch_calls=batch_calls,precision='FP32',seconds=time.monotonic()-start))
    print('REFERENCE COMPLETE:',checked,'identical YOLO frames;',source_checks,'Combined frame/seed passes.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--out',required=True);p.add_argument('--scenes',default='');p.add_argument('--seeds',default=','.join(map(str,M['seeds'])));p.add_argument('--max-frames',type=int,default=0);main(p.parse_args())

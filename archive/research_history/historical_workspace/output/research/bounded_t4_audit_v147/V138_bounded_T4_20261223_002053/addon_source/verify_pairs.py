"""Bit-exact functional proof. This phase is deliberately NOT a speed benchmark."""
from common_bounded import *
from bounded import BoundedOwn,invariants,counts
import argparse,time,csv

def attach_trace(own,trace):
    old=own.guard.bind
    def bind(qs):
        trace['queries']=exact_digest(model_queries(qs));trace['query_count']=len(qs);trace['candidate_count']=sum(len(q['candidates']) for q in qs)
        return old(qs)
    own.guard.bind=bind
    def score_hook(m,args,out):trace['scores'].append(exact_digest(out))
    own.guard.register_forward_hook(score_hook)

def main(args):
    device=setup(args.device);out=Path(args.out).resolve();scenes=args.scenes.split(',') if args.scenes else M['scenes'];seeds=[int(s) for s in args.seeds.split(',')];check_scope(scenes,seeds)
    plan=freeze_plan(out,dict(phase='functional_equivalence',device=args.device,mode=args.mode,scenes=scenes,seeds=seeds,max_frames=args.max_frames,methods=[f'{arm}_s{s}' for s in seeds for arm in ['V138','bounded']],GT_runtime=False,training=False,tuning=False,
        required='Exact per-frame output arrays; exact raw-association neural inputs/outputs; all re-link model inputs and outputs; live KF/track/alias state. Audit-only recent_refs is excluded. Stop at the first discrepancy.'))
    base.save(out/'environment.json',base.environment(device))
    model,_=base.load_motion(ASSETS/M['checkpoint']);model.to(device).eval().requires_grad_(False)
    rank,_=base.load_rank(ASSETS/M['rank_checkpoint']);rank.to(device).eval().requires_grad_(False)
    enc=base.encoder.build().to(device).eval().requires_grad_(False) if args.mode=='fresh' else None
    trace={};rank_log=[]
    def rank_pre(m,args):rank_log.append(('inputs',exact_digest(args)))
    def rank_post(m,args,out):rank_log.append(('outputs',exact_digest(out)))
    files=[];rows=[];layout={};start=time.monotonic();total_compares=0
    for inp in M['inputs']:
        scene=inp['scene']
        if scene not in scenes:continue
        N=min(args.max_frames,inp['frames']) if args.max_frames else inp['frames'];layout[scene]={'validation_frames':N};fps=inp['fps']
        cache=None
        if args.mode=='cached':
            with np.load(ASSETS/inp['cache']) as z:cache={k:z[k].copy() for k in ['boxes','reid','offsets']}
        own={}
        for seed in seeds:
            for arm,cls in [('V138',base.Own),('bounded',BoundedOwn)]:
                q=cls(scene,fps,seed,rank,device);base.warm_operators(model,rank,enc,q,device);own[arm,seed]=q
                trace[arm,seed]={};attach_trace(q,trace[arm,seed])
        h1=rank.register_forward_pre_hook(rank_pre);h2=rank.register_forward_hook(rank_post)
        allrows={(arm,seed):[] for arm,seed in own};query_count=0;candidate_count=0
        for f in range(1,N+1):
            image,x,tr=base.prepare(ASSETS/inp['images']/f'{f:06d}.jpg')
            with torch.inference_mode():
                fresh,feature=base.detect(model,x,tr,device)
                if cache is None:d=fresh;v=base.appearance(enc,image,d,device)
                else:a,b=cache['offsets'][f-1:f+1];d=cache['boxes'][a:b];v=cache['reid'][a:b]
                for seed in seeds:
                    results={};checks={}
                    for arm in ['V138','bounded']:
                        rank_log.clear();trc=trace[arm,seed];trc.clear();trc['scores']=[]
                        result,_=own[arm,seed].update(f,d,v,model,feature,tr,fps)
                        results[arm]=result.copy();checks[arm]=dict(trace=trc.copy(),rank=list(rank_log),state=exact_digest(state_for_equivalence(own[arm,seed])))
                    if not np.array_equal(results['V138'],results['bounded']) or checks['V138']!=checks['bounded']:
                        base.save(out/'FAILURE.json',dict(scene=scene,frame=f,seed=seed,outputs_equal=bool(np.array_equal(results['V138'],results['bounded'])),checks=checks))
                        raise AssertionError(f'Bounded equivalence failed: {scene}, frame {f}, seed {seed}. No success claim.')
                    invariants(own['bounded',seed]);total_compares+=1;query_count+=checks['V138']['trace']['query_count'];candidate_count+=checks['V138']['trace']['candidate_count']
                    for arm in ['V138','bounded']:allrows[arm,seed].extend(base.export(results[arm]))
            if f==1 or f%100==0 or f==N:print('VERIFY',scene,f,'/',N,'all seeds exact; elapsed_s',round(time.monotonic()-start),flush=True)
        h1.remove();h2.remove()
        for (arm,seed),rr in allrows.items():
            method=f'{arm}_s{seed}';p=out/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('w',newline='') as h:csv.writer(h).writerows(rr)
            digest=base.digest(p);base.save(p.with_suffix('.json'),dict(prediction_sha256=digest,GT_runtime=False));files.append(dict(path=str(p.relative_to(out)),sha256=digest))
            rows.append(dict(scene=scene,arm=arm,seed=seed,frames=N,queries=query_count,candidates=candidate_count,all_model_inputs_outputs_and_predictions_exact=True,**counts(own[arm,seed])))
        base.write(out/'retention_checks.csv',rows)
        del own,allrows,cache
    assert_plan(out,plan)
    base.save(out/'layout.json',{'full':layout});base.save(out/'methods.json',plan['methods'])
    base.save(out/'COMPLETE.json',dict(files=files,predictions_locked_before_GT=True,equivalence_passed=True,per_frame_seed_checks=total_compares,all_model_inputs_exact=True,all_outputs_exact=True,GT_runtime=False,seconds=time.monotonic()-start))
    print('EQUIVALENCE PASSED:',total_compares,'frame/seed comparisons',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--mode',choices=['fresh','cached'],default='fresh');p.add_argument('--out',required=True);p.add_argument('--seeds',default=','.join(map(str,M['seeds'])));p.add_argument('--scenes',default='');p.add_argument('--max-frames',type=int,default=0);main(p.parse_args())

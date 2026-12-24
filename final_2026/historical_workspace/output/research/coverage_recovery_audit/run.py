"""Coverage, exact FN accounting, visibility recovery and paired scene bootstrap."""
import argparse,csv,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('coverage_matching_context',ROOT/'detection_matching_study/run.py')
x=importlib.util.module_from_spec(spec);sys.modules[spec.name]=x;spec.loader.exec_module(x)
c=x.c
sys.path.insert(0,str(c.c.BASE))
from identity_safe import evaluate as identity_eval
METHODS=('joint_plain','priority_fused_lap','official_reference')
FLOORS=(.01,.05,.10,.60,.70)

def write(path,rows):
    if rows:c.c.write(path,rows)
    else:path.write_text('')
def xyxy(a):
    b=a.copy();np.add(a[:,0],a[:,2],out=b[:,2]);np.add(a[:,1],a[:,3],out=b[:,3]);return b

def iou(a,b):
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    wh=np.maximum(np.subtract(np.minimum(a[:,None,2:],b[None,:,2:]),np.maximum(a[:,None,:2],b[None,:,:2])),0.)
    inter=np.multiply(wh[:,:,0],wh[:,:,1]);aa=np.prod(np.subtract(a[:,2:],a[:,:2]),axis=1);bb=np.prod(np.subtract(b[:,2:],b[:,:2]),axis=1)
    union=np.empty_like(inter);np.add(aa[:,None],bb[None,:],out=union);np.subtract(union,inter,out=union)
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def cardinal(edges):
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(edges),perm_type='column')>=0)) if edges.size and edges.any() else 0

def visband(v):return 'low_lt_030' if v<.3 else 'partial_030_070' if v<.7 else 'high_ge_070'
def gapband(n):return '01_02' if n<=2 else '03_05' if n<=5 else '06_15' if n<=15 else '16_30' if n<=30 else '31_plus'
def bounded_runs(frames,bad):
    """Only contiguous GT presence with observed non-bad anchors on both sides."""
    out=[];a=None;prev=None
    for f in sorted(frames):
        if prev is not None and f!=prev+1:a=None
        if bad[f]:
            if a is None:a=f
        elif a is not None:
            if a-1 in frames and not bad[a-1]:out.append((a,f-1))
            a=None
        prev=f
    return out

def controls():
    a=np.array([[0.,0.,10.,10.],[5.,0.,15.,10.]]);saved=a.copy()
    assert np.allclose(iou(a,a),[[1,1/3],[1/3,1]]) and np.array_equal(a,saved)
    assert cardinal(np.array([[True],[True]]))==1
    assert cardinal(np.array([[True,True],[True,False]]))==2
    assert bounded_runs({1,2,3,4},{1:False,2:True,3:True,4:False})==[(2,3)]
    assert bounded_runs({1,3,4},{1:False,3:True,4:False})==[]
    assert bounded_runs({1,2},{1:True,2:False})==[]
    return True

def dataset(cls,split,method):
    cfg=cls.get_default_dataset_config()
    folder=x.OUT/'MOT17/trackers' if method!='official_reference' else c.ARCHIVE/'trackers'
    cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(folder),TRACKERS_TO_EVAL=[method if method!='official_reference' else 'full_bytetrack'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:r['validation_frames'] for s,r in split.items()})
    return cls(cfg)

def trace_custom(scene,info,method):
    """Read-only tracing: every exported row must exactly reproduce saved arrays."""
    mod,t=x.create(method,info['fps']);plain_low=mod.assign;plain_high=mod.high_assign
    frames=[];trace={};idx={}
    def high(tracks,dets,pred,min_iou,min_scores):
        trace.setdefault('retained',{}).update({q.id:dict(confirmed=q.confirmed,last_seen=q.last_seen,pred=pred[q.id].copy()) for q in tracks})
        result=plain_high(tracks,dets,pred,min_iou,min_scores)
        trace.setdefault('high_matched',set()).update(tracks[i].id for i,j in result)
        return result
    def low(tracks,dets,pred,min_iou,min_scores):
        trace['active_ids']={q.id for q in tracks}
        edges=iou(np.array([pred[q.id] for q in tracks]).reshape(-1,4),np.array([q.xyxy for q in dets]).reshape(-1,4))>=.5
        trace['low_eligible']={idx[id(dets[j])] for j in range(len(dets)) if edges[:,j].any()}
        return plain_low(tracks,dets,pred,min_iou,min_scores)
    mod.high_assign=high;mod.assign=low
    cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
    with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
    saved=np.loadtxt(x.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt'),delimiter=',',ndmin=2)
    for f,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        dets=[mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]];idx={id(q):j for j,q in enumerate(dets)}
        trace={};obs=t.update(dets)
        rows=[]
        for q in obs:
            l,top,r,bot=q.detection.xyxy;rows.append([f,q.track_id,l,top,r-l,bot-top,q.detection.score,-1,-1,-1])
        current=saved[saved[:,0]==f]
        assert np.array_equal(np.array(rows).reshape(-1,10),current),(scene,method,f)
        trace['exported']={idx[id(q.detection)]:q.track_id for q in obs}
        trace['boxes']=boxes[a:b].copy()
        frames.append(trace)
    return frames

def reason_custom(candidates,trace,kept,last_tid,frame):
    boxes=trace['boxes'];exp=trace['exported']
    if any(j in exp and exp[j] in kept for j in candidates):return 'support_exported_but_CLEAR_unmatched'
    if any(j in exp for j in candidates):return 'support_exported_but_preprocessing_removed'
    if any(boxes[j,4]>=.70 for j in candidates):return 'unused_high_newborn_confirmation_wait'
    if any(boxes[j,4]>=.60 for j in candidates):return 'unused_high_below_birth_070'
    if any(j in trace.get('low_eligible',set()) for j in candidates):return 'unused_low_active_edge_assignment_competition'
    retained=trace.get('retained',{});old=retained.get(last_tid)
    candidate_boxes=boxes[candidates,:4]
    if old and last_tid not in trace.get('high_matched',set()) and old['confirmed'] and old['last_seen']<frame-1 and iou(old['pred'][None],candidate_boxes).max(initial=0)>=.5:
        return 'unused_low_previous_GT_track_lost_ineligible'
    tentative=[q['pred'] for q in retained.values() if not q['confirmed']]
    if tentative and iou(np.stack(tentative),candidate_boxes).max(initial=0)>=.5:return 'unused_low_tentative_track_ineligible'
    return 'unused_low_active_pool_no_IoU_edge' if trace.get('active_ids') else 'unused_low_no_active_confirmed_track'

def main(reps):
    assert controls();c.m.verify_frozen_sources();OUT.mkdir(exist_ok=True)
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());archive_checks=json.loads((ROOT/'official_replay/results/checks.json').read_text());assert archive_checks['all_seven_archives_exact']
    refs={(r['sequence'],r['variant']):r for r in csv.DictReader((x.OUT/'combined_metrics.csv').open())}
    allrefs={(r['sequence'],r['variant']):r for r in csv.DictReader((x.OUT/'metrics.csv').open())}
    allrefs.update({(r['sequence'],'official_reference'):r for r in csv.DictReader((c.OUT/'combined_comparison.csv').open()) if r['variant']=='official_reference'})
    # Per-scene official metrics are reconstructed below; combined row independently checked.
    cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    datasets={m:dataset(cls,split,m) for m in METHODS}
    plan=dict(scope='Seven previously inspected MOT17 half-validation windows, 2652 frames; descriptive diagnostics and exploratory uncertainty, not independent validation.',
       coverage='Valid marked pedestrian GT. Any-box IoU>=.50 support and maximum-cardinality one-to-one raw-cache capacity at score floors .01,.05,.10,.60,.70. Raw cache includes candidates later ignored as distractors; this is optimistic geometry capacity, not AP/precision or achievable tracking.',
       FN='Actual preprocessed CLEAR FN, partitioned into no cached >=.01 support, support only below .10, or support >=.10. Custom supported FN receive a hierarchical trace label. These describe procedural opportunities, not unique causal blame. Official stage causes not inferred from smoothed box exports.',
       recovery='Contiguous valid-GT visibility<.30 runs bounded immediately before/after by visibility>=.30. Separate contiguous detector-support dropout runs. Missing annotations are not called occlusion. Anchor ID must be CLEAR-matched immediately before gap. First post-gap match in a maximum 5-frame continuous valid/visible observation window is classified same/different ID or no match. No skipping a first wrong-ID return to credit a later correct return.',
       recovery_conditions='Report all bounded events, anchor-available subset, first-post-frame detection support and detection-conditioned subset. These are descriptive conditional rates, not causal estimates.',
       bootstrap=dict(unit='Whole sequence (paired scene cluster bootstrap), NOT frame chunks',replicates=reps,seed=20261123,method='Resample seven complete scenes with replacement, same draws for all methods. Preserve all within-scene GT/tracker identities and matches. Recombine ID counts and per-alpha HOTA TP/FP/FN/AssA sufficient statistics. No arithmetic averaging of scene/chunk IDF1 or HOTA.',limitations='Only seven clusters; previously inspected development data; percentile intervals are exploratory and do not correct selection bias. No frame-chunk bootstrap performed.'),
       unchanged='No detector/tracker modifications. Instrumented custom replays must reproduce every saved export exactly. GT only offline.',
       sources={str(p):c.m.study.sha256(p) for p in [Path(__file__),ROOT/'detection_matching_study/run.py',c.c.BASE/'identity_safe.py',c.ARCHIVE/'environment.json']})
    c.m.study.save_json(OUT/'plan.json',plan)
    cov=defaultdict(Counter);fn=defaultdict(Counter);occlusion=[];switches=[];metrics_rows=[];hota_store={};checks={};gt_total=0
    fn_path=OUT/'FN_events.csv'
    with fn_path.open('w',newline='') as fh:
        fw=csv.DictWriter(fh,fieldnames=['sequence','variant','frame','original_frame','gt_id','visibility','category','trace_reason','max_cached_IoU','max_support_score']);fw.writeheader()
        for scene,info in split.items():
            n=info['validation_frames'];gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
            valid=gt[(gt[:,6]!=0)&(gt[:,7]==1)];vis={(int(r[0]),int(r[1])):float(r[8]) for r in valid};bygt=defaultdict(dict)
            for r in valid:bygt[int(r[1])][int(r[0])]=float(r[8])
            gt_total+=len(valid)
            cache=c.ARCHIVE/'cache'/(scene+'.npz');meta=json.loads((c.ARCHIVE/'cache_info.json').read_text())[scene]
            assert c.m.study.sha256(cache)==meta['cache_sha256']
            with np.load(cache) as f:raw=f['boxes'].copy();offsets=f['offsets'].copy()
            rawboxes=raw[:,:4].copy();rawboxes/=min(800/info['height'],1440/info['width'])
            scores=raw[:,4]*raw[:,5]
            support={};frame_overlaps=[];frame_scores=[]
            for f,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                current=valid[valid[:,0]==f];gids=current[:,1].astype(int);ov=iou(xyxy(current[:,2:6]),rawboxes[a:b]);sc=scores[a:b]
                frame_overlaps.append({int(g):ov[j] for j,g in enumerate(gids)});frame_scores.append(sc)
                for floor in FLOORS:
                    edges=(ov>=.5)&(sc[None,:]>=floor)
                    for band in ['ALL','low_lt_030','partial_030_070','high_ge_070']:
                        selected=np.array([True if band=='ALL' else visband(v)==band for v in current[:,8]],dtype=bool)
                        count=cov[scene,band,floor];count['GT']+=int(selected.sum());count['any_box_supported']+=int(edges[selected].any(axis=1).sum());count['one_to_one_capacity']+=cardinal(edges[selected])
                for j,g in enumerate(gids):support[f,int(g)]=bool(((ov[j]>=.5)&(sc>=.1)).any())
            for method in METHODS:
                ds=datasets[method];rawdata=ds.get_raw_seq_data(method if method!='official_reference' else 'full_bytetrack',scene);data=ds.get_preprocessed_seq_data(rawdata,'pedestrian')
                matched=[{} for _ in range(n)]
                metrics[0].observe_match=lambda f,t,g,v,s:matched[f-1].__setitem__(g,(t,v,s))
                clear=metrics[0].eval_sequence(data);hota=metrics[1].eval_sequence(data);identity=identity_eval(data)
                hota_store[method,scene]=hota
                r=dict(sequence=scene,variant=method,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDF1=100*identity['IDF1'],HOTA=100*float(np.mean(hota['HOTA'])),IDTP=identity['IDTP'],IDFP=identity['IDFP'],IDFN=identity['IDFN'])
                metrics_rows.append(r)
                if (scene,method) in allrefs:
                    for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(float(allrefs[scene,method][k])-r[k])<1e-8,(scene,method,k)
                traces=trace_custom(scene,info,method) if method!='official_reference' else None
                if traces:checks[scene+'/'+method]=True
                last_tid={};last_match_frame={};fn_count=0;sw_count=0
                for f in range(1,n+1):
                    original_ids=data['original_gt_ids'][f-1];assert set(map(int,original_ids))=={int(g) for ff,g in vis if ff==f}
                    kept=set(map(int,data['original_tracker_ids'][f-1]));sc=frame_scores[f-1]
                    for g in map(int,original_ids):
                        v=vis[f,g];band=visband(v);ov=frame_overlaps[f-1][g]
                        if g in matched[f-1]:
                            tid,_,sw=matched[f-1][g]
                            if sw:
                                sw_count+=1;previous=last_match_frame[g];gap=f-previous-1
                                switches.append(dict(sequence=scene,variant=method,frame=f,original_frame=info['first_original_frame']+f-1,gt_id=g,previous_track_id=last_tid[g],new_track_id=tid,missed_match_gap=gap,gap_band=gapband(gap) if gap else '00',visibility=v,visibility_band=band,low_visibility_since_last_match=any(vis.get((z,g),1.)<.3 for z in range(previous+1,f+1))))
                            last_tid[g]=tid;last_match_frame[g]=f
                            continue
                        fn_count+=1;eligible=(ov>=.5)&(sc>=.1)
                        if not ((ov>=.5)&(sc>=.01)).any():category='no_cached_box_at_001_IoU050'
                        elif not eligible.any():category='support_only_score_below_010'
                        else:category='support_ge_010_but_CLEAR_FN'
                        detail='not_applicable'
                        if category=='support_ge_010_but_CLEAR_FN':
                            if traces:
                                tr=traces[f-1];ov2=iou(xyxy(data['gt_dets'][f-1][np.array(original_ids)==g]),tr['boxes'][:,:4])[0]
                                candidates=np.flatnonzero(ov2>=.5).tolist();assert candidates
                                detail=reason_custom(candidates,tr,kept,last_tid.get(g),f)
                            else:detail='official_stage_not_traced_geometry_or_association_unresolved'
                        for scope in ['ALL',band]:
                            fn[scene,method,scope][category]+=1;fn[scene,method,scope]['FN']+=1
                            if detail!='not_applicable':fn[scene,method,scope]['reason__'+detail]+=1
                        fw.writerow(dict(sequence=scene,variant=method,frame=f,original_frame=info['first_original_frame']+f-1,gt_id=g,visibility=v,category=category,trace_reason=detail,max_cached_IoU=float(ov.max(initial=0)),max_support_score=float(sc[ov>=.5].max(initial=0))))
                assert fn_count==r['FN'] and sw_count==r['IDSW'],(scene,method,'FN/IDSW totals')
                for g,frames in bygt.items():
                    for kind,bad in [('visibility_lt_030',{f:v<.3 for f,v in frames.items()}),('detector_support_dropout',{f:not support[f,g] for f in frames})]:
                        for a,b in bounded_runs(set(frames),bad):
                            pre=a-1;post=b+1;prior=matched[pre-1].get(g);found=None;available=0
                            for f in range(post,min(post+5,n+1)):
                                if f not in frames or (kind=='visibility_lt_030' and frames[f]<.3):break
                                available+=1
                                if found is None and g in matched[f-1]:found=(f,matched[f-1][g][0])
                            outcome='no_anchor' if prior is None else 'no_post_match' if found is None else 'same_ID' if prior[0]==found[1] else 'different_ID'
                            occlusion.append(dict(sequence=scene,variant=method,kind=kind,gt_id=g,start_frame=a,end_frame=b,start_original_frame=info['first_original_frame']+a-1,gap_frames=b-a+1,gap_seconds=(b-a+1)/info['fps'],gap_band=gapband(b-a+1),pre_frame=pre,post_frame=post,anchor_available=prior is not None,anchor_track_id=prior[0] if prior else '',first_post_detection_support=support[post,g],first_post_match_frame=found[0] if found else '',first_post_track_id=found[1] if found else '',post_window_available_frames=available,post_window_truncated=available<5,outcome=outcome))
                print(scene,method,'coverage/FN/recovery and full metrics verified',flush=True)
    # Combine diagnostics with additive denominators, never average per-scene percentages.
    for key,count in list(cov.items()):cov['COMBINED_SEQ',key[1],key[2]].update(count)
    for key,count in list(fn.items()):fn['COMBINED_SEQ',key[1],key[2]].update(count)
    coverage_rows=[dict(sequence=s,visibility_band=b,score_floor=f,**v,any_box_coverage_pct=100*v['any_box_supported']/max(1,v['GT']),one_to_one_capacity_pct=100*v['one_to_one_capacity']/max(1,v['GT'])) for (s,b,f),v in cov.items()]
    fn_rows=[dict(sequence=s,variant=m,visibility_band=b,**v) for (s,m,b),v in fn.items()]
    for row in fn_rows:assert row['FN']==sum(row.get(k,0) for k in ['no_cached_box_at_001_IoU050','support_only_score_below_010','support_ge_010_but_CLEAR_FN'])
    write(OUT/'coverage.csv',coverage_rows);write(OUT/'FN_decomposition.csv',fn_rows);write(OUT/'recovery_events.csv',occlusion);write(OUT/'IDSW_events.csv',switches)
    recovery_groups=defaultdict(Counter)
    for e in occlusion:
        for scope in [e['sequence'],'COMBINED_SEQ']:
            for band in [e['gap_band'],'ALL']:
                v=recovery_groups[scope,e['variant'],e['kind'],band];v['events']+=1
                if e['anchor_available']:
                    v['anchored_events']+=1;v[e['outcome']]+=1
                    if e['first_post_detection_support']:
                        v['detection_conditioned_events']+=1;v['detection_conditioned_'+e['outcome']]+=1
    recovery_rows=[]
    for (s,m,k,b),v in recovery_groups.items():
        recovery_rows.append(dict(sequence=s,variant=m,kind=k,gap_band=b,**v,same_ID_rate_pct=100*v['same_ID']/v['anchored_events'] if v['anchored_events'] else '',detection_conditioned_same_ID_rate_pct=100*v['detection_conditioned_same_ID']/v['detection_conditioned_events'] if v['detection_conditioned_events'] else ''))
    write(OUT/'recovery_by_gap.csv',recovery_rows)
    # Pair identical physical GT events and require pre-gap anchors in ALL methods.
    event_groups=defaultdict(dict)
    for e in occlusion:event_groups[e['sequence'],e['kind'],e['gt_id'],e['start_frame'],e['end_frame']][e['variant']]=e
    paired=defaultdict(Counter)
    for group in event_groups.values():
        assert set(group)==set(METHODS)
        if not all(e['anchor_available'] for e in group.values()):continue
        for method,e in group.items():
            for band in ['ALL',e['gap_band']]:
                v=paired[method,e['kind'],band];v['common_anchor_events']+=1;v[e['outcome']]+=1
                v['truncated_post_windows']+=int(e['post_window_truncated'])
                if e['first_post_detection_support']:
                    v['detection_conditioned_events']+=1;v['detection_conditioned_'+e['outcome']]+=1
                if not e['post_window_truncated']:
                    v['full_5frame_events']+=1;v['full_5frame_'+e['outcome']]+=1
    write(OUT/'recovery_common_anchors.csv',[dict(variant=m,kind=k,gap_band=b,**v,same_ID_rate_pct=100*v['same_ID']/v['common_anchor_events'],detection_conditioned_same_ID_rate_pct=100*v['detection_conditioned_same_ID']/v['detection_conditioned_events'] if v['detection_conditioned_events'] else '') for (m,k,b),v in paired.items()])
    switchgroups=Counter((e['variant'],e['visibility_band'],e['gap_band'],e['low_visibility_since_last_match']) for e in switches)
    write(OUT/'IDSW_by_visibility_gap.csv',[dict(variant=m,visibility_band=v,missed_gap_band=b,low_visibility_since_last_match=low,IDSW=n) for (m,v,b,low),n in switchgroups.items()])
    combined=[]
    for m in METHODS:
        rr=[r for r in metrics_rows if r['variant']==m];r=dict(sequence='COMBINED_SEQ',variant=m)
        for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:r[k]=sum(q[k] for q in rr)
        r['IDF1']=200*r['IDTP']/(2*r['IDTP']+r['IDFP']+r['IDFN'])
        h=metrics[1].combine_sequences({s:hota_store[m,s] for s in split});r['HOTA']=100*float(np.mean(h['HOTA']))
        for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(r[k]-float(refs['COMBINED_SEQ',m][k]))<1e-8,(m,k)
        combined.append(r)
    write(OUT/'metrics_verified.csv',metrics_rows+combined)
    bootstrap(metrics_rows,hota_store,list(split),reps,combined,metrics[1])
    c.m.verify_frozen_sources()
    c.m.study.save_json(OUT/'checks.json',dict(controls=True,custom_replay_exact=checks,FN_IDSW_totals_exact=True,all_combined_metrics_match=True,valid_GT=gt_total,frames=sum(v['validation_frames'] for v in split.values()),identity_audited=True,original_sources_unchanged=True,bootstrap_replicates=reps))
    print('ALL DIAGNOSTICS COMPLETE',flush=True)

def bootstrap(rows,hstore,scenes,reps,combined,hmetric):
    lookup={(r['variant'],r['sequence']):r for r in rows};rng=np.random.default_rng(20261123);keys=['FP','FN','IDSW','Frag','IDF1','HOTA']
    dist={m:np.empty((reps,len(keys))) for m in METHODS}
    for j in range(reps):
        draw=rng.integers(0,len(scenes),size=len(scenes))
        for m in METHODS:
            r=[lookup[m,scenes[i]] for i in draw];tp=sum(q['IDTP'] for q in r);fp=sum(q['IDFP'] for q in r);fn=sum(q['IDFN'] for q in r)
            h=hmetric.combine_sequences({str(k):hstore[m,scenes[i]] for k,i in enumerate(draw)})
            dist[m][j]=[sum(q[k] for q in r) for k in keys[:4]]+[200*tp/(2*tp+fp+fn),100*float(np.mean(h['HOTA']))]
    out=[];ref={r['variant']:r for r in combined}
    for new,old in [('priority_fused_lap','joint_plain'),('priority_fused_lap','official_reference'),('official_reference','joint_plain')]:
        delta=np.subtract(dist[new],dist[old])
        for j,k in enumerate(keys):
            low,high=np.percentile(delta[:,j],[2.5,97.5])
            out.append(dict(variant=new,reference=old,metric=k,observed_delta=ref[new][k]-ref[old][k],bootstrap_low_025=low,bootstrap_high_975=high,interval_contains_zero=bool(low<=0<=high),unit='paired_whole_scene',replicates=reps))
    write(OUT/'bootstrap_CI.csv',out)
    np.savez_compressed(OUT/'bootstrap_draw_metrics.npz',**dist)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bootstrap-replicates',type=int,default=5000);args=p.parse_args();main(args.bootstrap_replicates)

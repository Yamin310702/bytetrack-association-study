def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());scenes=list(split);rawmetrics=read('metrics.csv');refs={(q['sequence'],q['variant']):q for q in rawmetrics};cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=METHODS,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg)
    prior=list(csv.DictReader((HERE.parent/'coverage_recovery_audit/results/recovery_events.csv').open()))
    cohort={(q['sequence'],int(q['gt_id']),int(q['start_frame']),int(q['end_frame'])) for q in prior if q['kind']=='visibility_lt_030' and q['variant']=='priority_fused_lap' and q['anchor_available']=='True'};assert len(cohort)==233
    selected=read('selected_recoveries.csv');byseq=defaultdict(list)
    for q in selected:byseq[q['sequence'],q['variant']].append(q)
    hstore={};counts={};cohort_counts=defaultdict(Counter);relink=[];stages=[];stagecounts=defaultdict(Counter)
    for scene,info in split.items():
        gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)];bygt=defaultdict(dict)
        for q in gt:bygt[int(q[1])][int(q[0])]=float(q[8])
        for method in METHODS:
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');matches=[{} for _ in range(info['validation_frames'])];bytrack={}
            def observe(frame,tid,gid,overlap,sw):matches[frame-1][gid]=(tid,overlap,sw);bytrack[frame,tid]=(gid,overlap,sw)
            metrics[0].observe_match=observe;clear=metrics[0].eval_sequence(data);hota=metrics[1].eval_sequence(data);identity=a.identity_eval(data);hstore[method,scene]=hota
            q=refs[scene,method]
            for k,field in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW'),('Frag','Frag')]:assert int(q[k])==int(clear[field])
            assert abs(float(q['IDF1'])-100*identity['IDF1'])<1e-8 and abs(float(q['HOTA'])-100*float(np.mean(hota['HOTA'])))<1e-8
            counts[method,scene]=dict(FP=int(q['FP']),FN=int(q['FN']),IDSW=int(q['IDSW']),Frag=int(q['Frag']),IDTP=identity['IDTP'],IDFP=identity['IDFP'],IDFN=identity['IDFN'])
            events_byframe=defaultdict(list)
            for e in byseq[scene,method]:events_byframe[int(e['frame'])].append(e)
            owners={}
            for frame,matched in enumerate(matches,1):
                for e in events_byframe[frame]:
                    tid=int(e['track_id']);hit=bytrack.get((frame,tid));prior_owner=owners.get(tid);kept=tid in data['original_tracker_ids'][frame-1]
                    outcome='ignored' if not kept else 'CLEAR_FP' if hit is None else 'unanchored_TP' if prior_owner is None else 'same_previous_GT' if prior_owner==hit[0] else 'cross_GT_owner_change'
                    stages.append(dict(e,outcome=outcome,previous_GT=prior_owner if prior_owner is not None else '',current_GT=hit[0] if hit else '',current_IDSW=hit[2] if hit else ''));stagecounts[method][outcome]+=1
                owners.update({tid:gid for gid,(tid,_,_) in matched.items()})
            for s,gid,start,end in sorted(cohort):
                if s!=scene:continue
                anchor=matches[start-2].get(gid);found=None;window=0
                for frame in range(end+1,min(end+6,info['validation_frames']+1)):
                    if frame not in bygt[gid] or bygt[gid][frame]<.3:break
                    window+=1
                    if found is None and gid in matches[frame-1]:found=(frame,matches[frame-1][gid][0])
                outcome='no_anchor' if anchor is None else 'no_post_match' if found is None else 'same_ID' if anchor[0]==found[1] else 'different_ID'
                cohort_counts[scene,method]['events']+=1;cohort_counts[scene,method][outcome]+=1
                relink.append(dict(sequence=scene,variant=method,gt_id=gid,start_frame=start,end_frame=end,gap=end-start+1,gap_band=a.gapband(end-start+1),outcome=outcome,anchor_ID=anchor[0] if anchor else '',first_post_ID=found[1] if found else '',post_window_frames=window))
            print(scene,method,'full-sequence metrics and fixed-cohort re-link verified',flush=True)
    write('relink_events.csv',relink);write('selected_recovery_outcomes.csv',stages);write('selected_outcome_summary.csv',[dict(variant=m,**v,total_selected=sum(v.values())) for m,v in stagecounts.items()])
    groups=defaultdict(Counter)
    for q in relink:
        for band in ['ALL',q['gap_band']]:groups[q['variant'],band]['events']+=1;groups[q['variant'],band][q['outcome']]+=1
    recovery=[dict(variant=m,gap_band=b,**v,same_ID_pct=100*v['same_ID']/v['events']) for (m,b),v in groups.items()]
    for q in recovery:assert q['events']==sum(q.get(k,0) for k in ['same_ID','different_ID','no_anchor','no_post_match'])
    write('relink_summary.csv',recovery)
    rng=np.random.default_rng(20261124);keys=['FP','FN','IDSW','Frag','IDF1','HOTA','same_ID_pp'];draws={m:np.empty((REPS,len(keys))) for m in METHODS}
    for j in range(REPS):
        draw=rng.integers(0,7,7)
        for method in METHODS:
            rr=[counts[method,scenes[i]] for i in draw];tp=sum(q['IDTP'] for q in rr);fp=sum(q['IDFP'] for q in rr);fn=sum(q['IDFN'] for q in rr);h=metrics[1].combine_sequences({str(k):hstore[method,scenes[i]] for k,i in enumerate(draw)})
            ev=sum(cohort_counts[scenes[i],method]['events'] for i in draw);same=sum(cohort_counts[scenes[i],method]['same_ID'] for i in draw)
            draws[method][j]=[sum(q[k] for q in rr) for k in keys[:4]]+[200*tp/(2*tp+fp+fn),100*float(np.mean(h['HOTA'])),100*same/ev]
    ci=[]
    for new,old in [('mlp_hsv','geometry_matched'),('mlp_hsv','mlp_archive'),('mlp_hsv','hsv_tuned'),('mlp_hsv','none'),('geometry_matched','mlp_archive'),('hsv_tuned','none')]:
        for j,k in enumerate(keys):
            lo,hi=np.percentile(np.subtract(draws[new][:,j],draws[old][:,j]),[2.5,97.5]);delta=(select(recovery,variant=new,gap_band='ALL')['same_ID_pct']-select(recovery,variant=old,gap_band='ALL')['same_ID_pct']) if k=='same_ID_pp' else float(refs['COMBINED_SEQ',new][k])-float(refs['COMBINED_SEQ',old][k])
            ci.append(dict(variant=new,reference=old,metric=k,observed_delta=delta,CI_low=lo,CI_high=hi,includes_zero=bool(lo<=0<=hi),replicates=REPS,unit='paired_whole_scene_fixed_OOF_predictions'))
    write('bootstrap_CI.csv',ci);np.savez_compressed(OUT/'bootstrap_draw_metrics.npz',**draws)
    # Pair metrics are secondary: these pairs came from no-recovery rollouts, not learned closed loop.
    pairrows=read('outer_pair_predictions.csv');pairstats=[]
    for method in ['geometry_matched','mlp_hsv','hsv_tuned']:
        for scene in scenes:
            rr=[q for q in pairrows if q['model']==method and q['sequence']==scene];score=np.array([float(q['score']) for q in rr]);y=np.array([int(q['label']) for q in rr]);threshold=float(rr[0]['threshold'])
            pairstats.append(dict(sequence=scene,model=method,threshold=threshold,**pair_stats(score,y,threshold)))
    write('outer_pair_metrics.csv',pairstats)
    report(recovery,ci,stagecounts)
    checks=json.loads((OUT/'verification_checks.json').read_text());checks.update(all_40_metric_rows_reverified=True,fixed_recovery_cohort=233,all_recovery_denominators_verified=True,bootstrap_replicates=REPS,bootstrap_limit='Exploratory resampling of fixed cross-fitted outputs; folds share training data, no retraining in resamples, no selection-bias correction or unseen-validation claim.')
    (OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2));c.m.verify_frozen_sources();print('NEURAL PILOT ANALYSIS COMPLETE',flush=True)

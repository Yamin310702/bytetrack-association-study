"""Exhaustive offline audit of EVERY frame in the existing 7 half-val windows.
No sampling, GT-based tracking or tracker-rule changes. Instrumented Kalman calls
are verified by byte-identical exported output for each scene and method.
"""
import csv, hashlib, io, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent.parent/'neural_recovery_reid'))
import reid_runtime as context
from assignment import iou_matrix, match_overlaps
from kalman import KalmanFilter as BaseKalman, measurement
import recovery_tracker as runtime

c=context.c
SOURCE=HERE.parent/'yolov8n_study/results'
EXPERIMENT=HERE/'results'
OUT=EXPERIMENT/'every_frame_audit'
METHODS={'E0_control':dict(low_recovery_gap=0),
         'E1_gap1':dict(low_recovery_gap=1),
         'E2_margin010':dict(low_recovery_gap=1,recovery_margin=.10)}


class AuditKalman(BaseKalman):
    def __init__(self,box):
        super().__init__(box); self.audit_count=0

    def predict(self):
        result=super().predict()
        self.audit_prediction=result.copy();self.audit_x=self.x.copy()
        self.audit_P=self.P.copy();self.audit_R=self.R.copy();self.audit_count+=1
        return result


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,rows):
    if not rows: path.write_text('');return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def xyxy(boxes):
    b=np.asarray(boxes,dtype=float).reshape(-1,4).copy()
    b[:,2:]+=b[:,:2]
    return b


def frame_axis(split):
    """Explicit inventory; validation frame one is NOT original frame one."""
    return [dict(sequence=s,frame=f,original_frame=i['first_original_frame']+f-1)
            for s,i in split.items() for f in range(1,i['validation_frames']+1)]


def main():
    OUT.mkdir(exist_ok=True)
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    assert sum(q['validation_frames'] for q in split.values())==2652
    cls,mm=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(EXPERIMENT/'MOT17/trackers'),
        TRACKERS_TO_EVAL=list(METHODS),BENCHMARK='MOT17',SPLIT_TO_EVAL='train',
        SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={s:i['validation_frames'] for s,i in split.items()})
    dataset=cls(cfg)
    references={(q['sequence'],q['variant']):q for q in csv.DictReader((EXPERIMENT/'metrics.csv').open())}
    candidate_map={(q['sequence'],q['variant'],int(q['frame']),int(q['track_id']),int(q['det_index'])):q
                   for q in csv.DictReader((EXPERIMENT/'candidate_margins.csv').open())}
    counts_by_stage=Counter();coverage=[];frames=[];gt_rows=[];associations=[];states=[]
    switches=[];fragments=[];margin_frames=[];metric_checks={};exact={};cache_hashes={}
    core_paths=[HERE.parent/'modular_tracker.py',HERE.parent/'kalman.py',HERE.parent/'assignment.py',HERE/'recovery_tracker.py',HERE/'ambiguity.py']
    core_before={str(p):sha(p) for p in core_paths}
    runtime.KalmanFilter=AuditKalman
    write(OUT/'frame_inventory.csv',frame_axis(split))
    for scene,info in split.items():
        path=SOURCE/'cache'/(scene+'.npz')
        cache_hashes[scene]=sha(path)
        assert cache_hashes[scene]==json.loads(path.with_suffix('.json').read_text())['cache_sha256']
        with np.load(path) as f: boxes,offsets=f['boxes'].copy(),f['offsets'].copy()
        frozen=boxes.copy(); canonical_gt=None
        for method,options in METHODS.items():
            raw=dataset.get_raw_seq_data(method,scene)
            data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
            assert data['num_timesteps']==info['validation_frames']==len(offsets)-1
            if canonical_gt is None:
                canonical_gt=[(x.copy(),y.copy()) for x,y in zip(data['original_gt_ids'],data['gt_dets'],strict=True)]
            else:
                assert all(np.array_equal(a,x) and np.array_equal(b,y) for (a,b),x,y in zip(canonical_gt,data['original_gt_ids'],data['gt_dets'],strict=True))
            hits=defaultdict(dict)
            mm[0].observe_match=lambda f,t,g,v,sw: hits[int(f)].__setitem__(int(t),(int(g),float(v),bool(sw)))
            result=mm[0].eval_sequence(data)
            for metric,key in [('CLR_FP','FP'),('CLR_FN','FN'),('IDSW','IDSW'),('Frag','Frag')]:
                assert int(result[metric])==int(references[scene,method][key])
            metric_checks[scene+'/'+method]=True
            tracker=runtime.Tracker(runtime.Config(**options,max_missed=info['fps']))
            exported=[]; owners={};gt_history={};frag_starts=Counter();prev_frag_matched=set()
            totals=Counter(); last_candidate_count=0
            for index in range(info['validation_frames']):
                frame=index+1; original=info['first_original_frame']+index
                aa,zz=offsets[index:index+2]; det=boxes[aa:zz]
                pre={t.id:dict(track=t,last_seen=t.last_seen,confirmed=t.confirmed,state=t.state,
                               count=t.filter.audit_count) for t in tracker.tracks}
                event_start=len(tracker.events)
                output=tracker.update(det)  # ONLY detections enter the actual tracker
                for f,tid,x,y,r,b,score in output:exported.append([f,tid,x,y,r-x,b-y,score,-1,-1,-1])
                ev=tracker.events[event_start:]; bytid={q['track_id']:q for q in ev}
                post={t.id:t for t in tracker.tracks}
                gid=np.asarray(data['original_gt_ids'][index],dtype=int)
                gbox=xyxy(data['gt_dets'][index]);gindex={int(g):i for i,g in enumerate(gid)}
                overlap=iou_matrix(gbox,det[:,:4]); high=det[:,4]>=.60
                best=overlap.max(1) if len(det) else np.zeros(len(gid))
                best_high=overlap[:,high].max(1) if high.any() else np.zeros(len(gid))
                support=best>=.50
                unique_pairs=match_overlaps(overlap,.50,'hungarian')
                hit=hits[frame]; bygt={g:(t,v,sw) for t,(g,v,sw) in hit.items()}
                retained=set(map(int,data['original_tracker_ids'][index]))
                tp=len(hit); fn=len(gid)-tp; fp=len(retained)-tp; ids=sum(q[2] for q in hit.values())
                assert all(t in bytid for t in hit)
                frag_events=[]
                # Exact evaluator semantics, including its empty-frame skip branches.
                if len(gid) and len(retained):
                    current=set(bygt)
                    for g in current-prev_frag_matched:
                        frag_starts[g]+=1
                        if frag_starts[g]>1:
                            t=bygt[g][0]; old=gt_history[g]
                            frag_events.append(dict(sequence=scene,variant=method,frame=frame,original_frame=original,
                                gt_id=g,previous_track_id=old[0],current_track_id=t,
                                previous_matched_frame=old[1],matched_output_gap=frame-old[1]-1,
                                stage=bytid[t]['stage'],same_ID=old[0]==t))
                    prev_frag_matched=current
                fragments.extend(frag_events)
                frame_counts=Counter();frame_fn_no_support=0
                for j,g in enumerate(gid):
                    g=int(g); m=bygt.get(g); prev=gt_history.get(g)
                    label='matched' if m else 'FN_no_cached_detection_support' if not support[j] else 'FN_with_cached_detection_support'
                    if not m and not support[j]:frame_fn_no_support+=1
                    gt_rows.append(dict(sequence=scene,variant=method,frame=frame,original_frame=original,
                        gt_id=g,output_status=label,any_cached_support=bool(support[j]),
                        best_detection_IoU=float(best[j]),high_cached_support=bool(best_high[j]>=.5),
                        n_supported_detections=int((overlap[j]>=.5).sum()),
                        best_det_index=int(np.argmax(overlap[j])) if len(det) else '',
                        matched_track_id=m[0] if m else '',matched_stage=bytid[m[0]]['stage'] if m else '',
                        box_GT_IoU=m[1] if m else '',IDSW=m[2] if m else False,
                        previous_matched_track_id=prev[0] if prev else '',
                        frames_since_last_match=frame-prev[1]-1 if prev else ''))
                for e in ev:
                    tid=e['track_id'];k=e['det_index'];stage=e['stage']; old=owners.get(tid);matched=hit.get(tid)
                    # Births away from first frame are tentative and have no output yet.
                    output_tids={int(q[1]) for q in output}
                    label=('tentative_no_output' if tid not in output_tids else 'ignored' if tid not in retained
                           else 'CLEAR_FP' if matched is None else 'unanchored_TP' if old is None
                           else 'same_previous_GT' if old[0]==matched[0] else 'cross_GT_owner_change')
                    old_index=gindex.get(old[0]) if old else None
                    owner_status=('no_previous_owner' if old is None else 'previous_owner_not_in_current_evaluation_GT'
                                  if old_index is None else 'previous_owner_with_detection_support'
                                  if support[old_index] else 'previous_owner_without_detection_support')
                    row=dict(sequence=scene,variant=method,frame=frame,original_frame=original,
                        track_id=tid,det_index=k,stage=stage,score=float(det[k,4]),association_IoU=e['IoU'],
                        output=tid in output_tids,outcome=label,
                        previous_GT=old[0] if old else '',previous_owner_frame=old[1] if old else '',
                        current_GT=matched[0] if matched else '',current_IDSW=matched[2] if matched else False,
                        previous_owner_status=owner_status,
                        old_owner_best_detection_IoU=float(best[old_index]) if old_index is not None else '',
                        selected_box_old_owner_IoU=float(overlap[old_index,k]) if old_index is not None else '',
                        margin_applied=method=='E2_margin010' and stage=='recovery')
                    if tid in pre and pre[tid]['track'].filter.audit_count>pre[tid]['count']:
                        filt=pre[tid]['track'].filter
                        residual=measurement(det[k,:4])-filt.audit_x[:4]
                        S=filt.audit_P[:4,:4]+filt.audit_R
                        row.update(predicted_cx=float(filt.audit_x[0]),predicted_cy=float(filt.audit_x[1]),
                            residual_center_pixels=float(np.linalg.norm(residual[:2])),
                            innovation_NIS_4D=float(residual@np.linalg.solve(S,residual)),
                            predicted_center_sigma_x=float(np.sqrt(max(filt.audit_P[0,0],0))))
                        if old_index is not None:
                            row['prediction_old_owner_IoU']=float(iou_matrix([filt.audit_prediction],[gbox[old_index]])[0,0])
                            row['prediction_old_owner_center_error']=float(np.linalg.norm(filt.audit_x[:2]-measurement(gbox[old_index])[:2]))
                    cand=candidate_map.get((scene,method,frame,tid,k))
                    if cand:
                        row.update(row_margin=cand['row_margin'],column_margin=cand['col_margin'],margin_allowed=cand['allowed'])
                    associations.append(row);counts_by_stage[method,stage,label]+=1;frame_counts[stage]+=1
                    if matched and matched[2]:
                        prev=gt_history[matched[0]]
                        switches.append(dict(row,gt_previous_track_id=prev[0],matched_output_gap=frame-prev[1]-1))
                for tid in sorted(set(pre)|set(post)):
                    before=pre.get(tid);after=post.get(tid);e=bytid.get(tid)
                    status=('new_confirmed' if after and not before and after.confirmed else 'new_tentative' if after and not before
                            else 'expired' if not after and before['confirmed'] else 'tentative_removed' if not after
                            else 'matched' if e else 'lost')
                    states.append(dict(sequence=scene,variant=method,frame=frame,original_frame=original,
                        track_id=tid,status=status,pre_state=before['state'] if before else '',
                        pre_confirmed=before['confirmed'] if before else '',
                        missed_frames_before=frame-before['last_seen']-1 if before else '',
                        previous_GT=owners[tid][0] if tid in owners else '',
                        stage=e['stage'] if e else '',post_last_seen=after.last_seen if after else '',
                        post_confirmed=after.confirmed if after else '',
                        active_low_eligible_at_start=bool(before and before['confirmed'] and before['last_seen']==frame-1),
                        lost_low_gap1_eligible_at_start=bool(before and before['confirmed'] and frame-before['last_seen']-1==1)))
                for tid,(g,v,sw) in hit.items():owners[tid]=(g,frame);gt_history[g]=(tid,frame)
                fresh=tracker.recovery_candidates[last_candidate_count:]
                last_candidate_count=len(tracker.recovery_candidates)
                rejected=sum(not q['allowed'] for q in fresh)
                margin_frames.append(dict(sequence=scene,variant=method,frame=frame,original_frame=original,
                    low_boxes=int((~high).sum()),gap1_lost_pool_at_start=sum(bool(q['confirmed'] and frame-q['last_seen']-1==1) for q in pre.values()),
                    eligible_recovery_edges=len(fresh),accepted_mask_edges=sum(q['allowed'] for q in fresh),
                    rejected_mask_edges=rejected,selected_recoveries=frame_counts['recovery'],
                    margin_applied_to_stage=method=='E2_margin010'))
                frames.append(dict(sequence=scene,variant=method,frame=frame,original_frame=original,
                    detections=len(det),high_detections=int(high.sum()),low_detections=int((~high).sum()),
                    GT=len(gid),GT_with_detection_support=int(support.sum()),
                    maximum_one_to_one_detection_support=len(unique_pairs),
                    TP=tp,FN=fn,FP=fp,IDSW=ids,Frag=len(frag_events),
                    FN_no_cached_detection_support=frame_fn_no_support,FN_with_cached_detection_support=fn-frame_fn_no_support,
                    raw_outputs=len(output),ignored_outputs=len(output)-len(retained),
                    selected_high=frame_counts['high'],selected_low=frame_counts['low'],
                    selected_confirmation=frame_counts['confirmation'],selected_recovery=frame_counts['recovery'],
                    births=frame_counts['birth'],recovery_mask_rejected_edges=rejected,
                    owner_changes=sum(q['outcome']=='cross_GT_owner_change' for q in associations[-len(ev):]) if ev else 0))
                totals.update(TP=tp,FN=fn,FP=fp,IDSW=ids,Frag=len(frag_events),frames=1)
                if method=='E0_control':
                    coverage.append(dict(sequence=scene,frame=frame,original_frame=original,GT=len(gid),
                        GT_with_detection_support=int(support.sum()),maximum_one_to_one_support=len(unique_pairs),
                        high_support=int((best_high>=.5).sum()),detections=len(det)))
            stream=io.StringIO(newline='');csv.writer(stream).writerows(exported)
            archived=EXPERIMENT/'MOT17/trackers'/method/'data'/(scene+'.txt')
            assert stream.getvalue().encode()==archived.read_bytes(),(scene,method,'instrumentation changed output')
            exact[scene+'/'+method]=True
            for key in ['FP','FN','IDSW','Frag']:assert totals[key]==int(references[scene,method][key]),(scene,method,key,totals[key])
            assert totals['frames']==info['validation_frames']
            assert np.array_equal(boxes,frozen)
            print(scene,method,'EVERY FRAME checked; byte-exact replay; counts',dict(totals),flush=True)
    expected=2652*3
    assert len(frames)==len(margin_frames)==expected
    assert len({(q['sequence'],q['variant'],q['frame']) for q in frames})==expected
    assert len(gt_rows)==3*sum(q['GT'] for q in coverage)
    assert all(sha(p)==core_before[str(p)] for p in core_paths)
    write(OUT/'frame_audit.csv',frames);write(OUT/'GT_observation_audit.csv',gt_rows)
    write(OUT/'all_associations.csv',associations);write(OUT/'track_lifecycle_by_frame.csv',states)
    write(OUT/'all_IDSW_events.csv',switches);write(OUT/'all_fragmentation_events.csv',fragments)
    write(OUT/'margin_audit_every_frame.csv',margin_frames);write(OUT/'detection_coverage_every_frame.csv',coverage)
    write(OUT/'stage_outcome_summary.csv',[dict(variant=m,stage=s,outcome=o,count=n) for (m,s,o),n in sorted(counts_by_stage.items())])
    write(OUT/'owner_change_cases.csv',[q for q in associations if q['outcome']=='cross_GT_owner_change'])
    write(OUT/'per_scene_summary.csv',summarize(frames,['sequence','variant']))
    combined=summarize(frames,['variant']);write(OUT/'combined_frame_summary.csv',combined)
    notes=dict(scope='ALL 2652 frames in existing seven MOT17 half-validation windows, no sampling. This is not all 5316 original full-sequence frames.',
        definitions=dict(detection_support='Any cached YOLOv8n score>=.10 box at GT IoU>=.50; candidate support not detector AP or feasible identity guarantee',
            one_to_one_support='Maximum-cardinality GT-to-cached-box matching at IoU .50; offline upper-bound coverage, not actual tracker performance',
            FN_with_support='Descriptive remaining FN, may include one-to-one conflicts, crowding, thresholds, lifecycle or association; not uniquely matching fault',
            owner_change='Track last CLEAR-matched GT differs from current CLEAR GT. Different from GT-centric CLEAR IDSW; local consistency, not human-certified identity',
            visibility='No GT absence or output gap is automatically called physical occlusion',
            margin='Only E2 EXTRA gap1 lost-low stage uses margin. High, original active-low, confirmation and births unchanged',
            NIS='4D innovation with predicted P+R. Descriptive only, not a newly applied gate',
            stages='Events include tentative births which have no output; kept separate from TP/FP',
            gap='frame-last_seen-1, source image-frame mapping retained'),
        frame_rows=len(frames),GT_observation_rows=len(gt_rows),association_rows=len(associations),lifecycle_rows=len(states),
        all21_instrumented_exports_byte_exact=exact,all21_CLEAR_counts_reproduced=metric_checks,
        all_frame_sums_reproduce_FP_FN_IDSW_Frag=True,identical_GT_across_models=True,core_sources_unchanged=True,
        GT_only_offline=True,source_hashes=core_before,cache_hashes=cache_hashes,
        audit_source_sha256=sha(Path(__file__)))
    (OUT/'checks.json').write_text(json.dumps(notes,indent=2))
    for q in combined:print(q,flush=True)


def summarize(rows,keys):
    sums={}
    fields=['GT','TP','FN','FP','IDSW','Frag','FN_no_cached_detection_support','FN_with_cached_detection_support',
            'selected_high','selected_low','selected_confirmation','selected_recovery','births','owner_changes','recovery_mask_rejected_edges']
    for q in rows:
        key=tuple(q[k] for k in keys)
        if key not in sums:sums[key]=dict(zip(keys,key),frames=0,**{f:0 for f in fields})
        sums[key]['frames']+=1
        for f in fields:sums[key][f]+=q[f]
    return list(sums.values())


if __name__=='__main__':main()

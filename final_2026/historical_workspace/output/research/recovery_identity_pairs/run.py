"""Trace which previous GT/track identities are joined by low-score recovery."""
import csv,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('pair_recovery_runner',ROOT/'lost_recovery_controlled/run.py');r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
spec=importlib.util.spec_from_file_location('pair_audit_helpers',ROOT/'coverage_recovery_audit/run.py');a=importlib.util.module_from_spec(spec);sys.modules[spec.name]=a;spec.loader.exec_module(a)
c=r.c
METHODS=tuple(m for m in r.CONFIGS if m!='control')
def read(p):return list(csv.DictReader(p.open()))
def write(name,rows):
    if rows:c.c.write(OUT/name,rows)
    else:(OUT/name).write_text('')

def main():
    cv2.setNumThreads(2);OUT.mkdir(exist_ok=True);c.m.verify_frozen_sources()
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());cls,metric=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(r.OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(METHODS),BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:v['validation_frames'] for s,v in split.items()});dataset=cls(cfg)
    previous={(q['sequence'],q['variant'],int(q['frame']),int(q['track_id'])):q for q in read(r.OUT/'recovery_event_outcomes.csv')}
    results=[];edges=[];pair_summary=Counter();checks={};histories=[]
    c.m.study.save_json(OUT/'plan.json',dict(scope='Same 7 inspected MOT17 half-validation windows. All four tested recovery variants. Offline identity-owner diagnostics, not an appearance method or deployed GT rule.',
      ownership='For every selected recovery, compare track most recent earlier CLEAR-matched GT with current CLEAR-matched GT. Different known GT IDs = observed CLEAR ownership change. No previous GT => unanchored, not automatically wrong. CLEAR FP and ignored exports remain separate; they are not automatically cross-person recovery.',
      pair='Record chosen source track A, previous GT of A, recovered GT B, most recent previous track of B, and whether that previous track was eligible for the selected detection. Track IDs only comparable within the same scene/variant.',
      tracing='Log pre-update recovery candidate graph, IoU/motion gates, lost-gap, row/column competition and full retained-track status. Read GT only for offline labels; no GT enters assignment. Every frame export must exactly reproduce the archived treatment output.',
      limitations='CLEAR associations are evaluator/geometry labels. Last-matched GT ownership can be ambiguous or historically contaminated; recent matching purity is reported. A geometry FP is not proof of a background detector error. Candidate competition describes choices; it does not establish unique physical causes.',
      source_sha256={str(p):c.m.study.sha256(p) for p in [Path(__file__),ROOT/'lost_recovery_controlled/run.py',ROOT/'coverage_recovery_audit/run.py',c.m.PROJECT/'tracker.py']}))
    for scene,info in split.items():
        n=info['validation_frames'];cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
        for method in METHODS:
            raw=dataset.get_raw_seq_data(method,scene);data=dataset.get_preprocessed_seq_data(raw,'pedestrian');matches=[{} for _ in range(n)];bytrack={}
            def observe(f,t,g,v,sw):matches[f-1][g]=(t,v,sw);bytrack[f,t]=(g,v,sw)
            metric[0].observe_match=observe;clear=metric[0].eval_sequence(data)
            mod,tracker=r.create(method,info['fps']);plain=mod.recovery_assign;history={};gt_owner={};track_matches=defaultdict(list);obj_indices={};snapshot={}
            def traced(tracks,dets,predictions,min_iou,min_scores):
                nonlocal snapshot
                snapshot={};frame=tracker.frame
                if not tracks or not dets:return plain(tracks,dets,predictions,min_iou,min_scores)
                dboxes=np.stack([d.xyxy for d in dets]);overlap=a.iou(np.stack([predictions[t.id] for t in tracks]),dboxes)
                rn=np.empty_like(overlap);ma=np.empty_like(overlap)
                for i,t in enumerate(tracks):rn[i],ma[i],_=r.motion_distance(t,dboxes)
                base=(overlap>=min_iou)&(np.array([d.score for d in dets])[None]>=np.array(min_scores)[:,None])
                gate=r.CONFIGS[method][1];allowed=base&(True if gate=='none' else ((rn if gate=='Rnorm' else ma)<=r.GATE))
                pairs=plain(tracks,dets,predictions,min_iou,min_scores)
                alltracks={t.id:t for t in tracker.tracks};pool_ids={t.id:i for i,t in enumerate(tracks)}
                for i,j in pairs:
                    track=tracks[i];d=dets[j];tid=track.id;prior=history.get(tid);hit=bytrack.get((frame,tid));target=hit[0] if hit else None
                    curr_gt=gt[gt[:,0]==frame];ovgt=a.iou(d.xyxy[None],a.xyxy(curr_gt[:,2:6]))[0]
                    near=[(int(q[1]),float(v)) for q,v in zip(curr_gt,ovgt,strict=True) if v>=.5];near.sort(key=lambda q:-q[1])
                    kept=tid in data['original_tracker_ids'][frame-1]
                    if not kept:category='ignored_export'
                    elif hit:
                        category='unanchored_to_GT' if prior is None else 'same_previous_GT' if prior[0]==target else 'cross_GT_owner_change'
                    elif not near:category='FP_no_GT_support_IoU050'
                    elif prior and any(g==prior[0] for g,_ in near):category='FP_overlaps_previous_GT_competition'
                    else:category='FP_overlaps_other_or_unanchored_GT'
                    target_owner=gt_owner.get(target) if target is not None else None
                    other_tid=target_owner[0] if target_owner else None
                    other=alltracks.get(other_tid);other_iou='';other_rn='';other_ma='';other_eligible=False
                    if other is None:status='no_prior_GT_track' if other_tid is None else 'not_retained'
                    else:
                        other_iou=float(a.iou(predictions[other.id][None],d.xyxy[None])[0,0]);rr,mm,_=r.motion_distance(other,d.xyxy[None]);other_rn=float(rr[0]);other_ma=float(mm[0])
                        if other.id in pool_ids:
                            other_eligible=bool(allowed[pool_ids[other.id],j]);status='recovery_eligible' if other_eligible else 'recovery_pool_but_IoU_or_motion_gate_failed'
                        elif other.last_seen==frame:status='already_matched_earlier_this_frame'
                        elif other.last_seen==frame-1:status='active_previous_frame_excluded_from_lost_pool'
                        elif not other.confirmed:status='tentative_excluded'
                        else:status='outside_recovery_gap_or_other_exclusion'
                    competing=[(tracks[k].id,float(overlap[k,j]),history.get(tracks[k].id,(None,None))[0]) for k in range(len(tracks)) if allowed[k,j]]
                    competing.sort(key=lambda q:-q[1]);alternatives=[v for k,v,_ in competing if k!=tid]
                    row_alternatives=[float(overlap[i,k]) for k in range(len(dets)) if k!=j and allowed[i,k]]
                    recent=track_matches[tid][-5:];purity=sum(q[1]==prior[0] for q in recent)/len(recent) if prior and recent else ''
                    rec=dict(sequence=scene,variant=method,frame=frame,original_frame=info['first_original_frame']+frame-1,chosen_track_id=tid,source_previous_GT=prior[0] if prior else '',source_previous_match_frame=prior[1] if prior else '',source_recent_match_count=len(recent),source_recent_GT_purity=purity,
                       recovered_GT=target if target is not None else '',category=category,current_CLEAR_IDSW=bool(hit[2]) if hit else False,target_previous_track_id=other_tid if other_tid is not None else '',target_previous_match_frame=target_owner[1] if target_owner else '',target_track_status=status,target_track_prediction_IoU=other_iou,target_track_Rnorm_d2=other_rn,target_track_maha_d2=other_ma,target_track_eligible_for_this_box=other_eligible,
                       missed_frames=frame-track.last_seen-1,score=d.score,selected_prediction_IoU=float(overlap[i,j]),selected_Rnorm_d2=float(rn[i,j]),selected_maha_d2=float(ma[i,j]),eligible_tracks_for_box=len(competing),competing_track_ids=json.dumps([q[0] for q in competing]),competing_track_previous_GT=json.dumps([q[2] for q in competing]),competing_track_IoU=json.dumps([q[1] for q in competing]),column_IoU_margin=float(overlap[i,j])-max(alternatives) if alternatives else '',row_IoU_margin=float(overlap[i,j])-max(row_alternatives) if row_alternatives else '',nearby_GT_ids=json.dumps([q[0] for q in near]),nearby_GT_IoU=json.dumps([q[1] for q in near]),source_GT_current_track=matches[frame-1].get(prior[0],('',None,None))[0] if prior else '',cache_detection_index=obj_indices[id(d)],x1=float(d.xyxy[0]),y1=float(d.xyxy[1]),x2=float(d.xyxy[2]),y2=float(d.xyxy[3]),pred_x1=float(predictions[tid][0]),pred_y1=float(predictions[tid][1]),pred_x2=float(predictions[tid][2]),pred_y2=float(predictions[tid][3]))
                    snapshot[tid]=rec;results.append(rec)
                    if category=='cross_GT_owner_change':pair_summary[scene,method,tid,prior[0],target,other_tid,status]+=1
                    for k,box_iou,oldgt in competing:
                        edges.append(dict(sequence=scene,variant=method,frame=frame,chosen_track_id=tid,candidate_track_id=k,candidate_previous_GT=oldgt,selected=k==tid,prediction_IoU=box_iou,recovered_GT=target,category=category))
                return pairs
            mod.recovery_assign=traced
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                dets=[mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]];obj_indices={id(d):start+j for j,d in enumerate(dets)}
                obs=tracker.update(dets)
                actual=np.array([[frame,q.track_id,q.detection.xyxy[0],q.detection.xyxy[1],q.detection.xyxy[2]-q.detection.xyxy[0],q.detection.xyxy[3]-q.detection.xyxy[1],q.detection.score] for q in obs]).reshape(-1,7)
                expected=np.array([[frame,tid,*box,float(score)] for tid,box,score in zip(raw['tracker_ids'][frame-1],raw['tracker_dets'][frame-1],raw['tracker_confidences'][frame-1],strict=True)]).reshape(-1,7)
                assert np.array_equal(actual,expected),(scene,method,frame)
                for q in obs:
                    if q.stage=='recovery':
                        rec=snapshot[q.track_id];old=previous[scene,method,frame,q.track_id]
                        assert float(old['score'])==q.detection.score and int(old['missed_frames'])==rec['missed_frames']
                        assert (str(rec['recovered_GT']) if rec['recovered_GT']!='' else '')==old['GT_id']
                for gid,(tid,_,sw) in matches[frame-1].items():
                    history[tid]=(gid,frame);gt_owner[gid]=(tid,frame);track_matches[tid].append((frame,gid))
            assert len(tracker.recovery_events)==sum(1 for q in results if q['sequence']==scene and q['variant']==method)
            checks[scene+'/'+method]=True
            print(scene,method,'all exports exact; ownership/candidate graph traced',flush=True)
    assert len(results)==len(previous)==1458,(len(results),len(previous))
    write('all_recovery_identity_events.csv',results)
    wrong=[q for q in results if q['category']=='cross_GT_owner_change'];write('cross_GT_recovery_events.csv',wrong);write('competing_track_edges.csv',edges)
    write('cross_GT_track_pairs.csv',[dict(sequence=s,variant=m,chosen_track_id=t,source_previous_GT=g,recovered_GT=h,target_previous_track_id=other,target_track_status=status,events=n) for (s,m,t,g,h,other,status),n in pair_summary.most_common()])
    counts=Counter((q['variant'],q['category']) for q in results);write('identity_category_counts.csv',[dict(variant=m,category=k,events=n) for (m,k),n in counts.items()])
    c.m.study.save_json(OUT/'checks.json',dict(all_28_scene_variant_exports_exact=checks,all_1458_recovery_events_accounted=True,prior_stage_labels_match=True,original_sources_unchanged=True))
    c.m.verify_frozen_sources();print('OWNERSHIP AUDIT COMPLETE:',len(wrong),'CLEAR ownership changes',flush=True)
if __name__=='__main__':main()

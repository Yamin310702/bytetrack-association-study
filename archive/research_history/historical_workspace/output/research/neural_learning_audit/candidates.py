"""Offline candidate coverage under an exact no-recovery rollout; no online GT rules."""
import csv,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'neural_recovery_study'));import runtime as n
spec=importlib.util.spec_from_file_location('candidate_safe_helpers',ROOT/'coverage_recovery_audit/run.py');a=importlib.util.module_from_spec(spec);sys.modules[spec.name]=a;spec.loader.exec_module(a)
c=n.c

def write(name,rows):
    if rows:c.c.write(OUT/name,rows)
    else:(OUT/name).write_text('')
def main():
    cv2.setNumThreads(2);c.m.verify_frozen_sources();split=json.loads((c.ARCHIVE/'split_info.json').read_text());cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(n.r.OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=['control'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:v['validation_frames'] for s,v in split.items()});ds=cls(cfg)
    opportunities=[];graphs=defaultdict(Counter);summaries=defaultdict(Counter);exact={}
    for scene,info in split.items():
        data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data('control',scene),'pedestrian');matches=[{} for _ in range(info['validation_frames'])]
        metrics[0].observe_match=lambda f,t,g,v,sw:matches[f-1].__setitem__(g,t)
        clear=metrics[0].eval_sequence(data)
        gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);frames={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)}
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        expected=np.loadtxt(n.r.OUT/'MOT17/trackers/control/data'/(scene+'.txt'),delimiter=',',ndmin=2)
        mod,t=n.create_base('recovery',info['fps']);track_owner={};gt_owner={};recent=defaultdict(list);internal_last_seen={};snapshot={}
        def trace(tracks,dets,pred,min_iou,min_scores):
            nonlocal snapshot
            snapshot=dict(retained={q.id:dict(last_seen=q.last_seen,confirmed=q.confirmed,prediction=pred[q.id].copy()) for q in t.tracks},pool_ids={q.id for q in tracks},leftover=np.array([d.xyxy for d in dets]).reshape(-1,4))
            if tracks and dets:
                ov=a.iou(np.stack([pred[q.id] for q in tracks]),np.stack([d.xyxy for d in dets]));ma=np.stack([n.r.motion_distance(q,np.stack([d.xyxy for d in dets]))[1] for q in tracks])
                current=frames[t.frame];valid=(current[:,6]!=0)&(current[:,7]==1);det_gt=a.iou(np.stack([d.xyxy for d in dets]),a.xyxy(current[:,2:6]));labels=np.full(ov.shape,-1,dtype=int)
                for i,q in enumerate(tracks):
                    prior=track_owner.get(q.id);past=recent[q.id][-5:]
                    if prior is None or prior[1]!=q.last_seen or len(past)<2 or any(g!=prior[0] for _,g in past):continue
                    for j,d in enumerate(dets):
                        supporters=np.flatnonzero((det_gt[j]>=.5)&valid)
                        if ((det_gt[j]>=.5)&~valid).any() or len(supporters)>1:continue
                        labels[i,j]=int(len(supporters)==1 and int(current[supporters[0],1])==prior[0])
                for floor in [.1,.3,.5]:
                    for gate in ['none','maha']:
                        eligible=(ov>=floor)&(True if gate=='none' else ma<=n.r.GATE);v=graphs[scene,floor,gate];v['edges']+=int(eligible.sum());v['positive']+=int((eligible&(labels==1)).sum());v['negative']+=int((eligible&(labels==0)).sum());v['unknown_or_ambiguous']+=int((eligible&(labels<0)).sum())
            return []
        mod.recovery_assign=trace;exported=[]
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            current_boxes=boxes[start:end];low=current_boxes[(current_boxes[:,4]>=.1)&(current_boxes[:,4]<.6),:4];obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in current_boxes])
            for q in obs:
                x,y,xx,yy=q.detection.xyxy;exported.append([frame,q.track_id,x,y,xx-x,yy-y,q.detection.score,-1,-1,-1])
            current=frames[frame];valid=current[(current[:,6]!=0)&(current[:,7]==1)]
            for q in valid:
                gid=int(q[1])
                if gid in matches[frame-1]:continue
                summaries[scene]['actual_FN']+=1
                support=a.iou(a.xyxy(q[None,2:6]),low)[0]>=.5
                if not support.any():summaries[scene]['FN_without_low_score_support']+=1;continue
                summaries[scene]['FN_with_low_score_support']+=1;prior=gt_owner.get(gid);category='';clean=False;max_iou='';min_ma='';track_id=prior[0] if prior else None
                if prior is None:category='no_previous_GT_track_ID'
                elif track_owner.get(track_id,(None,None))[0]!=gid:category='previous_track_now_owned_by_other_GT'
                elif len(recent[track_id][-5:])<2 or any(g!=gid for _,g in recent[track_id][-5:]):category='recent_source_GT_history_inconsistent'
                elif internal_last_seen.get(track_id)!=prior[1]:category='last_track_observation_not_GT_matched'
                else:
                    clean=True;st=snapshot['retained'].get(track_id)
                    if st is None:category='previous_track_not_retained'
                    elif st['last_seen']==frame:category='previous_track_used_in_earlier_stage'
                    elif track_id not in snapshot['pool_ids']:category='previous_track_not_eligible_lost_state_or_gap'
                    else:
                        remaining=snapshot['leftover'];left_support=a.iou(a.xyxy(q[None,2:6]),remaining)[0]>=.5
                        if not left_support.any():category='supporting_low_boxes_consumed_earlier'
                        else:
                            supported=remaining[left_support];vals=a.iou(st['prediction'][None],supported)[0];max_iou=float(vals.max());track=next(z for z in t.tracks if z.id==track_id);min_ma=float(n.r.motion_distance(track,supported)[1].min())
                            category='correct_pair_in_IoU050_graph' if max_iou>=.5 else 'correct_track_prediction_fails_IoU050'
                summaries[scene][category]+=1
                if clean:summaries[scene]['clean_prior_ID_opportunities']+=1
                opportunities.append(dict(sequence=scene,frame=frame,original_frame=info['first_original_frame']+frame-1,GT_id=gid,previous_track_id=track_id if track_id is not None else '',clean_previous_owner=clean,category=category,low_support_boxes=int(support.sum()),correct_pair_max_prediction_IoU=max_iou,correct_pair_min_mahalanobis_d2=min_ma,visibility=float(q[8])))
            for gid,tid in matches[frame-1].items():gt_owner[gid]=(tid,frame);track_owner[tid]=(gid,frame);recent[tid].append((frame,gid))
            for q in t.tracks:internal_last_seen[q.id]=q.last_seen
        assert np.array_equal(np.asarray(exported),expected),scene;assert summaries[scene]['actual_FN']==int(clear['CLR_FN']);exact[scene]=True
        print(scene,'candidate opportunities audited; control exact',flush=True)
    for key,v in list(graphs.items()):graphs['COMBINED_SEQ',key[1],key[2]].update(v)
    for key,v in list(summaries.items()):summaries['COMBINED_SEQ'].update(v)
    write('FN_candidate_opportunities.csv',opportunities);write('candidate_coverage_summary.csv',[dict(sequence=s,**v) for s,v in summaries.items()]);write('candidate_graph_sensitivity.csv',[dict(sequence=s,IoU_floor=f,gate=g,**v) for (s,f,g),v in graphs.items()])
    training=json.loads((ROOT/'neural_recovery_study/results/data_checks.json').read_text());base=graphs['COMBINED_SEQ',.5,'none'];assert base['positive']==training['positive'] and base['negative']==training['negative'] and base['edges']==training['candidates']
    total=summaries['COMBINED_SEQ'];assert total['FN_with_low_score_support']==len(opportunities)
    n.c.m.study.save_json(OUT/'candidate_checks.json',dict(all_seven_control_exports_exact=exact,default_graph_labels_match_training_inventory=True,actual_FN_reproduced=True,GT_used_offline_only=True,unchanged_tracking=True,original_sources_unchanged=True,scope='GT observations that are actual no-recovery CLEAR FN and have raw low-score support. This is not all possible identity errors or a detector-coverage ceiling. Broader graph counts are offline opportunities, not tracking gains.'))
    c.m.verify_frozen_sources();print('CANDIDATE AUDIT COMPLETE',dict(total),flush=True)
if __name__=='__main__':main()

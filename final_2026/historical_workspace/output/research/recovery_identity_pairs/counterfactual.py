"""GT-selected diagnostic interventions: skip one update or ban/reassign one pair."""
import csv,importlib.util,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('pair_context',HERE/'run.py');p=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p;spec.loader.exec_module(p)
r=p.r;c=p.c;a=p.a
CASES=[('A','MOT17-05-FRCNN',43,14),('B','MOT17-02-FRCNN',126,49),('C','MOT17-02-FRCNN',85,37),('D','MOT17-02-FRCNN',163,9)]
def read(path):return list(csv.DictReader(path.open()))
def main():
    cv2.setNumThreads(2);split=json.loads((c.ARCHIVE/'split_info.json').read_text());events=read(OUT/'cross_GT_recovery_events.csv');cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    output_rows=[];chosen=[];pair_decisions=[];verified=[];timelines=[]
    for label,scene,event_frame,event_tid in CASES:
        case=next(q for q in events if q['variant']=='buffer_iou' and q['sequence']==scene and int(q['frame'])==event_frame and int(q['chosen_track_id'])==event_tid)
        assert float(case['source_recent_GT_purity'])==1 and int(case['source_recent_match_count'])>=3
        assert int(case['source_previous_match_frame'])==event_frame-int(case['missed_frames'])-1
        chosen.append(dict(case,case=label));info=split[scene];cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        reference=r.OUT/'MOT17/trackers/buffer_iou/data'/(scene+'.txt');saved=np.loadtxt(reference,delimiter=',',ndmin=2)
        target=np.array([float(case[k]) for k in ['x1','y1','x2','y2']]);base_rows=None;base_metrics=None
        for mode in ['unchanged','skip_update','ban_pair_reassign']:
            name='case'+label+'_'+mode;mod,t=r.create('buffer_iou',info['fps']);plain=mod.recovery_assign;count=[0]
            def intercepted(tracks,dets,pred,min_iou,min_scores):
                pairs=plain(tracks,dets,pred,min_iou,min_scores)
                if t.frame!=event_frame:return pairs
                indices=[(i,j) for i,j in pairs if tracks[i].id==event_tid and np.array_equal(dets[j].xyxy,target)]
                assert len(indices)==1,(label,mode,indices);i,j=indices[0];count[0]+=1
                if mode=='skip_update':new=[v for v in pairs if v!=(i,j)]
                elif mode=='ban_pair_reassign':
                    ov=a.iou(np.stack([pred[q.id] for q in tracks]),np.stack([d.xyxy for d in dets]));allowed=(ov>=min_iou)&(np.array([d.score for d in dets])[None]>=np.asarray(min_scores)[:,None]);allowed[i,j]=False
                    reward=np.empty_like(ov);np.add(ov,min(ov.shape)+1.,out=reward);reward[~allowed]=0.;rr,cc=linear_sum_assignment(reward,maximize=True)
                    new=[(int(ii),int(jj)) for ii,jj in zip(rr,cc,strict=True) if allowed[ii,jj]]
                else:new=pairs
                for ii,jj in new:pair_decisions.append(dict(case=label,mode=mode,track_id=tracks[ii].id,selected_case_box=bool(np.array_equal(dets[jj].xyxy,target)),score=dets[jj].score))
                return new
            mod.recovery_assign=intercepted;rows=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]])
                assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
                for q in obs:
                    x,y,xx,yy=q.detection.xyxy;rows.append([frame,q.track_id,x,y,xx-x,yy-y,q.detection.score,-1,-1,-1])
            assert count[0]==1
            array=np.array(rows);assert np.array_equal(array[array[:,0]<event_frame],saved[saved[:,0]<event_frame])
            first=next((frame for frame in range(1,info['validation_frames']+1) if not np.array_equal(array[array[:,0]==frame],saved[saved[:,0]==frame])),None)
            assert first==(None if mode=='unchanged' else event_frame)
            path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            if mode=='unchanged':assert path.read_bytes()==reference.read_bytes()
            c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(cache)))
            cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={scene:info['validation_frames']});dataset=cls(cfg)
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,scene),'pedestrian');matches={}
            metrics[0].observe_match=lambda f,tid,g,v,sw:matches.__setitem__((f,g),(tid,v,sw))
            clear=metrics[0].eval_sequence(data);identity=a.identity_eval(data);hota=metrics[1].eval_sequence(data)
            values=dict(FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDF1=100*identity['IDF1'],HOTA=100*float(np.mean(hota['HOTA'])))
            if mode=='unchanged':base_metrics=values
            source=int(case['source_previous_GT']);target_gt=int(case['recovered_GT']);old_target=int(case['target_previous_track_id'])
            window=range(event_frame,min(event_frame+10,info['validation_frames']+1));GTframecount=sum((f,target_gt) in matches for f in window)
            for ff in window:
                for role,gid in [('source',source),('target',target_gt)]:
                    hit=matches.get((ff,gid))
                    timelines.append(dict(case=label,mode=mode,sequence=scene,frame=ff,original_frame=info['first_original_frame']+ff-1,role=role,GT_id=gid,matched_track_id=hit[0] if hit else '',IDSW=hit[2] if hit else ''))
            out=dict(case=label,sequence=scene,mode=mode,variant=name,event_frame=event_frame,original_frame=int(case['original_frame']),chosen_wrong_track=event_tid,source_GT=source,target_GT=target_gt,target_previous_track=old_target,**values,**{'delta_'+k:values[k]-base_metrics[k] for k in values},first_changed_frame=first if first else '',target_event_track=matches.get((event_frame,target_gt),('',None,None))[0],target_event_IDSW=matches.get((event_frame,target_gt),('',None,None))[2],source_event_track=matches.get((event_frame,source),('',None,None))[0],target_next10_matched_frames=GTframecount,target_next10_previous_ID_frames=sum(matches.get((f,target_gt),('',None,None))[0]==old_target for f in window))
            output_rows.append(out);verified.append(dict(case=label,mode=mode,exact_before_event=True,first_changed_frame=first))
        print('Case',label,scene,'original frame',case['original_frame'],'both single-event interventions verified',flush=True)
    p.write('selected_cases.csv',chosen);p.write('counterfactual_metrics.csv',output_rows);p.write('counterfactual_pair_decisions.csv',pair_decisions);p.write('counterfactual_GT_timelines.csv',timelines)
    c.m.study.save_json(OUT/'counterfactual_checks.json',dict(cases=verified,unchanged_controls_byte_exact=True,one_selected_pair_intervened_per_replay=True,no_changes_before_event=True,first_difference_exact_event_frame=True,unique_outputs=True,GT_use='Cases selected offline with GT. Fixed frame/track/box interventions are diagnostic oracles, not deployable filters and not a valid estimate of overall improvement. Skip mode holds other assignments fixed; ban mode reoptimizes only the same recovery call with one pair forbidden. Original association logger logs proposal pairs; only exported actual outputs and counterfactual_pair_decisions are used here.',metric_scope='Each row evaluates its full half-validation scene. Repeated scene rows are separate interventions; do not sum across cases.'))
    c.m.verify_frozen_sources()
if __name__=='__main__':main()

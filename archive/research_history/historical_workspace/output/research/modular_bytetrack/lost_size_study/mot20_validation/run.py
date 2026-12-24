"""Fixed E1/F1 cross-dataset replay and whole-sequence evaluation on MOT20."""
import csv,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import protocol as p
sys.path.insert(0,str(p.PROJECT));sys.path.insert(0,str(p.STUDY));sys.path.insert(0,str(p.PROJECT/'ambiguity_recovery'))
from size_tracker import Tracker,Config
from recovery_tracker import Tracker as Reference,Config as ReferenceConfig
from assignment import iou_matrix
sys.path.insert(0,str(p.PROJECT.parent/'neural_recovery_reid'))
import reid_runtime as context
c=context.c


def cache(info):
    path=p.OUT/'cache'/(info['sequence']+'.npz');meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['cache_sha256']==p.sha(path)
    assert meta['signature']['weights_sha256']==p.sha(p.WEIGHTS) and meta['signature']['arguments']==p.ARGS
    with np.load(path) as f:boxes,offsets=f['boxes'].copy(),f['offsets'].copy()
    assert len(offsets)==info['frames']+1 and offsets[0]==0 and offsets[-1]==len(boxes)
    assert boxes.shape[1]==5 and (boxes[:,4]>=.1).all()
    return boxes,offsets,meta


def track(plan):
    checks={};inventory=[]
    frame_path=p.OUT/'frame_inventory.csv';events_path=p.OUT/'events.csv'
    frame_keys=['sequence','variant','frame','detections','outputs','held_lost_tracks']
    event_keys=['sequence','variant','frame','track_id','det_index','stage','IoU','missed_frames','matching_size_source']
    with frame_path.open('w',newline='') as ff,events_path.open('w',newline='') as ef:
        fw=csv.DictWriter(ff,fieldnames=frame_keys);fw.writeheader()
        ew=csv.DictWriter(ef,fieldnames=event_keys);ew.writeheader()
        for info in plan['input_inventory']:
            scene=info['sequence'];boxes,offsets,meta=cache(info);frozen=boxes.copy()
            inventory.append(dict(sequence=scene,frames=info['frames'],cache_sha256=meta['cache_sha256']))
            for method,opts in p.METHODS.items():
                t=Tracker(Config(**opts,max_missed=info['fps']))
                reference=Reference(ReferenceConfig(low_recovery_gap=1,max_missed=info['fps'])) if method=='E1_gap1' else None
                target=p.OUT/'MOT20/trackers'/method/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:
                    writer=csv.writer(f)
                    for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                        result=t.update(boxes[a:z])
                        if reference is not None:
                            assert result==reference.update(boxes[a:z]),(scene,frame,'E1 reference mismatch')
                            reference.events.clear();reference.recovery_candidates.clear()
                        for f_,tid,x,y,r,b,s in result:writer.writerow([f_,tid,x,y,r-x,b-y,s,-1,-1,-1])
                        fw.writerow(dict(sequence=scene,variant=method,frame=frame,detections=int(z-a),
                            outputs=len(result),held_lost_tracks=len(t.geometry_audit)))
                        assert all(q['missed_frames']>=1 for q in t.geometry_audit)
                        ew.writerows(dict(sequence=scene,variant=method,**q) for q in t.events)
                        t.events.clear();t.geometry_audit.clear();t.recovery_candidates.clear()
                        if frame%500==0:print(scene,method,'tracking',frame,'/',info['frames'],flush=True)
                assert np.array_equal(boxes,frozen)
                p.save(target.with_suffix('.json'),dict(prediction_sha256=p.sha(target),cache_sha256=meta['cache_sha256']))
                if reference is not None:checks[scene]=True
                print(scene,method,'TRACK COMPLETE',flush=True)
    p.write(p.OUT/'cache_inventory.csv',inventory)
    p.save(p.OUT/'tracking_checks.json',dict(all8931_E1_frames_exact_to_original_tracker=checks,
        both_methods_same_unchanged_caches=True,all17862_model_frames=True,
        original_F1_sources_unchanged=True,GT_only_offline=True))


def evaluate(plan):
    cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    for info in plan['input_inventory']:
        target=p.OUT/'gt'/info['sequence']/'gt/gt.txt';target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(Path(info['gt']).read_bytes());assert p.sha(target)==info['GT_sha256']
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(p.OUT/'gt'),
        TRACKERS_FOLDER=str(p.OUT/'MOT20/trackers'),TRACKERS_TO_EVAL=list(p.METHODS),BENCHMARK='MOT20',
        SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={q['sequence']:q['frames'] for q in plan['input_inventory']})
    ds=cls(cfg);rows=[];frame_rows=[];switches=[];stage_counts=Counter();coverage=[]
    event_map={}
    with (p.OUT/'events.csv').open() as f:
        for q in csv.DictReader(f):
            event_map[q['sequence'],q['variant'],int(q['frame']),int(q['track_id'])]=q
    for method in p.METHODS:
        result={m.get_name():{} for m in metrics};lowhits={};support_totals={}
        for info in plan['input_inventory']:
            scene=info['sequence'];boxes,offsets,meta=cache(info)
            target=p.OUT/'MOT20/trackers'/method/'data'/(scene+'.txt')
            assert json.loads(target.with_suffix('.json').read_text())['prediction_sha256']==p.sha(target)
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian')
            hit=defaultdict(dict)
            metrics[0].observe_match=lambda f,t,g,v,sw:hit[int(f)].__setitem__(int(g),(int(t),float(v),bool(sw)))
            result['CLEAR'][scene]=metrics[0].eval_sequence(data)
            print(scene,method,'CLEAR done; HOTA evaluating',flush=True)
            result['HOTA'][scene]=metrics[1].eval_sequence(data)
            result['Identity'][scene]=c.c.evaluation.identity_evaluate(data)
            gt=np.loadtxt(info['gt'],delimiter=',',ndmin=2)
            low={(int(q[0]),int(q[1])) for q in gt if q[6]!=0 and int(q[7])==1 and q[8]<.30}
            seen={(f,g) for f,gg in hit.items() for g in gg};lowhits[scene]=(len(low),len(low&seen))
            totals=Counter();support_counts=Counter();last={}
            for index in range(info['frames']):
                frame=index+1;tp=len(hit[frame]);ids=sum(q[2] for q in hit[frame].values())
                fn=len(data['gt_ids'][index])-tp;fp=len(data['tracker_ids'][index])-tp
                current=boxes[offsets[index]:offsets[index+1]]
                gbox=data['gt_dets'][index].copy();gbox[:,2:]+=gbox[:,:2]
                ov=iou_matrix(gbox,current[:,:4]);supported=(ov>=.5).any(1)
                fn_with=fn_without=0
                for j,g in enumerate(data['original_gt_ids'][index]):
                    if int(g) not in hit[frame]:
                        if supported[j]:fn_with+=1
                        else:fn_without+=1
                assert fn_with+fn_without==fn
                support_counts.update(FN_no_detection_support=fn_without,FN_with_detection_support=fn_with)
                frame_rows.append(dict(sequence=scene,variant=method,frame=frame,GT=len(gbox),TP=tp,FN=fn,FP=fp,IDSW=ids,
                    FN_no_detection_support=fn_without,FN_with_detection_support=fn_with))
                totals.update(FP=fp,FN=fn,IDSW=ids)
                for gid,(tid,v,sw) in hit[frame].items():
                    e=event_map[scene,method,frame,tid]
                    if sw:
                        old=last[gid];stage_counts[method,e['stage']]+=1
                        switches.append(dict(sequence=scene,variant=method,frame=frame,gt_id=gid,
                            previous_track_id=old[0],new_track_id=tid,matched_output_gap=frame-old[1]-1,
                            stage=e['stage'],matching_size_source=e.get('matching_size_source',''),box_GT_IoU=v))
                    last[gid]=(tid,frame)
            for key,field in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert totals[key]==int(result['CLEAR'][scene][field])
            support_totals[scene]=support_counts
            print(scene,method,'ALL METRICS COMPLETE',flush=True)
        for m in metrics:result[m.get_name()]['COMBINED_SEQ']=m.combine_sequences(result[m.get_name()])
        lowhits['COMBINED_SEQ']=tuple(map(sum,zip(*lowhits.values())))
        support_totals['COMBINED_SEQ']=sum(support_totals.values(),Counter())
        for scene in [q['sequence'] for q in plan['input_inventory']]+['COMBINED_SEQ']:
            clear,hota,identity=(result[n][scene] for n in ['CLEAR','HOTA','Identity'])
            row=dict(sequence=scene,variant=method,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),
                IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),MOTA=100*float(clear['MOTA']),
                IDF1=100*float(identity['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),
                IDTP=int(identity['IDTP']),IDFP=int(identity['IDFP']),IDFN=int(identity['IDFN']),
                low_visibility_gt=lowhits[scene][0],low_visibility_matched=lowhits[scene][1],
                low_visibility_recall_pct=100*lowhits[scene][1]/lowhits[scene][0] if lowhits[scene][0] else None,
                **dict(support_totals[scene]))
            assert row['FN']==row['FN_no_detection_support']+row['FN_with_detection_support']
            rows.append(row)
    p.write(p.OUT/'metrics.csv',rows);combined=[q for q in rows if q['sequence']=='COMBINED_SEQ']
    p.write(p.OUT/'combined_metrics.csv',combined);p.write(p.OUT/'frame_audit.csv',frame_rows)
    p.write(p.OUT/'IDSW_events.csv',switches)
    p.write(p.OUT/'IDSW_by_stage.csv',[dict(variant=m,stage=s,IDSW=stage_counts[m,s]) for m in p.METHODS for s in ['high','low','confirmation','recovery','birth']])
    assert len(frame_rows)==17862
    for q in combined:print(q,flush=True)
    p.verify()
    p.save(p.OUT/'checks.json',dict(frozen_protocol_verified=True,all4_scenes_all8931_frames=True,
        all17862_model_frame_audits=True,all_frame_counts_reconcile=True,whole_sequence_Identity_and_HOTA_combination=True,
        parameters_and_F1_sources_unchanged=True,GT_only_offline=True,
        previous_MOT20_exposure_disclosed=True,pristine_holdout_claim=False))
    c.m.verify_frozen_sources()


def main():
    plan=p.verify();track(plan);evaluate(plan)


if __name__=='__main__':main()

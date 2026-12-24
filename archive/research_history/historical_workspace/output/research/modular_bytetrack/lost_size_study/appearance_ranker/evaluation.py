"""Whole-scene evaluator reused unchanged from the prior audited tracker study."""
import json
from collections import Counter,defaultdict
import numpy as np
import common as a

def evaluate(split,methods):
    cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),
        TRACKERS_FOLDER=str(a.OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',
        SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()})
    ds=cls(cfg);rows=[];frame_rows=[];switches=[]
    original={(q['sequence'],q['variant']):q for q in a.read(a.STUDY/'results/metrics.csv')}
    for method in methods:
        result={m.get_name():{} for m in metrics}
        for scene,info in split.items():
            path=a.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');md=json.loads(path.with_suffix('.json').read_text())
            assert a.sha(path)==md['prediction_sha256'] and a.sha(a.SOURCE/'cache'/(scene+'.npz'))==md['cache_sha256']
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');hits=defaultdict(dict)
            metrics[0].observe_match=lambda f,t,g,v,sw:hits[int(f)].__setitem__(int(g),(int(t),float(v),bool(sw)))
            result['CLEAR'][scene]=metrics[0].eval_sequence(data)
            result['HOTA'][scene]=metrics[1].eval_sequence(data)
            result['Identity'][scene]=a.c.c.evaluation.identity_evaluate(data)
            totals=Counter();last={}
            for frame in range(1,info['validation_frames']+1):
                tp=len(hits[frame]);fn=len(data['gt_ids'][frame-1])-tp;fp=len(data['tracker_ids'][frame-1])-tp;ids=sum(q[2] for q in hits[frame].values())
                frame_rows.append(dict(sequence=scene,variant=method,frame=frame,TP=tp,FN=fn,FP=fp,IDSW=ids));totals.update(FP=fp,FN=fn,IDSW=ids)
                for gid,(tid,ov,sw) in hits[frame].items():
                    if sw:switches.append(dict(sequence=scene,variant=method,frame=frame,original_frame=info['first_original_frame']+frame-1,
                        gt_id=gid,previous_track_id=last[gid][0],new_track_id=tid,matched_output_gap=frame-last[gid][1]-1,box_GT_IoU=ov))
                    last[gid]=(tid,frame)
            for k,j in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert totals[k]==int(result['CLEAR'][scene][j])
        for m in metrics:result[m.get_name()]['COMBINED_SEQ']=m.combine_sequences(result[m.get_name()])
        for scene in list(split)+['COMBINED_SEQ']:
            clear,hota,ident=[result[n][scene] for n in ['CLEAR','HOTA','Identity']]
            row=dict(sequence=scene,variant=method,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),
                IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),IDTP=int(ident['IDTP']),IDFP=int(ident['IDFP']),IDFN=int(ident['IDFN']))
            if method=='F1_reference':
                for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(row[k]-float(original[scene,'F1_lost_size_hold'][k]))<1e-8
            rows.append(row)
        print(method,'whole-scene metrics complete',flush=True)
    a.write(a.OUT/'metrics.csv',rows);combined=[q for q in rows if q['sequence']=='COMBINED_SEQ']
    a.write(a.OUT/'combined_metrics.csv',combined);a.write(a.OUT/'frame_audit.csv',frame_rows);a.write(a.OUT/'IDSW_events.csv',switches)
    assert len(frame_rows)==2652*len(methods)
    for q in combined:print(q,flush=True)

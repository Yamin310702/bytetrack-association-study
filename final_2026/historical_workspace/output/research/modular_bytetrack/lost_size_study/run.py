"""One-factor ablation: E1 gap1 versus association-only lost-size holding."""
import csv,hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent
PRIOR=PROJECT/'ambiguity_recovery';OUT=HERE/'results';SOURCE=PROJECT/'yolov8n_study/results'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PRIOR))
from size_tracker import Tracker,Config
sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c
spec=importlib.util.spec_from_file_location('size_study_prior_evaluator',PRIOR/'run.py')
evaluation=importlib.util.module_from_spec(spec);sys.modules[spec.name]=evaluation;spec.loader.exec_module(evaluation)
METHODS={'E1_gap1':dict(low_recovery_gap=1,hold_lost_size=False),
         'F1_lost_size_hold':dict(low_recovery_gap=1,hold_lost_size=True)}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):evaluation.write(p,rows)


def main():
    OUT.mkdir(exist_ok=True)
    tests=json.loads((HERE/'test_checks.json').read_text());assert all(tests.values())
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    cores=[PROJECT/'modular_tracker.py',PROJECT/'kalman.py',PROJECT/'assignment.py',PRIOR/'recovery_tracker.py',PRIOR/'ambiguity.py']
    hashes={str(p):sha(p) for p in cores+[HERE/'size_tracker.py',HERE/'matching_geometry.py',Path(__file__),PRIOR/'run.py']}
    plan=dict(date='2026-11-28',methods=METHODS,config=asdict(Config()),
        mechanism='For confirmed retained tracks whose state is lost at frame start, matching center=Kalman predicted center, matching width/height=last raw observed box. Geometry used for high and extra gap1 recovery. Active/tentative matching unchanged.',
        unchanged='Kalman prediction/update and covariance code, all thresholds/gates, stage order, gap1 scope, birth/confirmation/expiry, buffer=sourceFPS, raw detection output geometry, evaluator, cached detections',
        covariance='No filter-state/covariance modification by helper. When different associations result, later state/covariance naturally diverge.',
        margin='Off in BOTH fresh methods. E2 margin .10 was diagnostic source of the retrospective 26-case list, not the comparison baseline.',
        scope='All 2652 frames / 7 previously inspected MOT17 half-validation windows; exploratory development, no independent generalization claim',
        subgroup='26 events selected retrospectively from E2; compare same GT at fixed pre-event anchor and return frames within EACH variant. Never compare raw track IDs across variants.',
        GT='Offline evaluation and subgroup audit only; runtime tracker receives detections only',source_sha256=hashes)
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2))
    events=[];geometry=[];frame_rows=[];exact={};inventory=[]
    for scene,info in split.items():
        cache=SOURCE/'cache'/(scene+'.npz');meta=json.loads(cache.with_suffix('.json').read_text())
        assert sha(cache)==meta['cache_sha256']
        with np.load(cache) as f:boxes,offsets=f['boxes'].copy(),f['offsets'].copy()
        frozen=boxes.copy();assert len(offsets)==info['validation_frames']+1
        inventory.append(dict(sequence=scene,frames=len(offsets)-1,cache_sha256=sha(cache)))
        for method,opts in METHODS.items():
            tracker=Tracker(Config(**opts,max_missed=info['fps']));rows=[]
            for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                n=len(tracker.geometry_audit)
                output=tracker.update(boxes[a:z])
                for f,tid,x,y,r,b,s in output:rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
                new=tracker.geometry_audit[n:]
                frame_rows.append(dict(sequence=scene,variant=method,frame=frame,
                    original_frame=info['first_original_frame']+frame-1,detections=int(z-a),outputs=len(output),
                    lost_tracks_size_held=len(new)))
                assert all(q['missed_frames']>=1 for q in new)
            target=OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
            if method=='E1_gap1':
                assert target.read_bytes()==(PRIOR/'results/MOT17/trackers/E1_gap1/data'/(scene+'.txt')).read_bytes()
                exact[scene]=True
            events.extend(dict(sequence=scene,variant=method,**q) for q in tracker.events)
            geometry.extend(dict(sequence=scene,variant=method,**q) for q in tracker.geometry_audit)
            assert np.array_equal(boxes,frozen)
            print(scene,method,'frames',info['validation_frames'],'outputs',len(rows),'held-size predictions',len(tracker.geometry_audit),flush=True)
    write(OUT/'events.csv',events);write(OUT/'geometry_changes.csv',geometry)
    write(OUT/'frame_inventory.csv',frame_rows);write(OUT/'cache_inventory.csv',inventory)
    evaluation.OUT=OUT;evaluation.METHODS=METHODS
    evaluation.evaluate(split,events)
    baseline={(q['sequence'],q['variant']):q for q in read(PRIOR/'results/metrics.csv')}
    fresh=read(OUT/'metrics.csv')
    for q in fresh:
        if q['variant']=='E1_gap1':
            for k in ['FP','FN','IDSW','Frag','IDF1','HOTA','IDTP','IDFP','IDFN']:
                assert abs(float(q[k])-float(baseline[q['sequence'],'E1_gap1'][k]))<1e-8
    audit(split,events,frame_rows)
    assert len(frame_rows)==2652*2 and len({(q['sequence'],q['variant'],q['frame']) for q in frame_rows})==5304
    assert all(sha(p)==hashes[str(p)] for p in cores)
    checks=dict(all7_E1_exports_byte_exact=exact,all8_E1_metric_rows_exact=True,
        all5304_frame_entries_present=True,all_methods_same_unchanged_caches=True,original_sources_unchanged=True,
        size_changes_only_for_previously_lost_confirmed_tracks=True,GT_only_offline=True,tests=tests,
        subgroup_uses_within_variant_fixed_GT_anchors=True,development_only=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))


def audit(split,events,frame_inventory):
    cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),
        TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(METHODS),BENCHMARK='MOT17',
        SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={s:i['validation_frames'] for s,i in split.items()})
    ds=cls(cfg);reference={(q['sequence'],q['variant']):q for q in read(OUT/'metrics.csv')}
    targets=read(PRIOR/'results/every_frame_audit/lost26_cases/selected_26.csv')
    event_lookup={(q['sequence'],q['variant'],q['frame'],q['track_id']):q for q in events}
    size_count={(q['sequence'],q['variant'],q['frame']):q['lost_tracks_size_held'] for q in frame_inventory}
    subgroup=[];association_rows=[];frame_audit=[]
    for method in METHODS:
        for scene,info in split.items():
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian')
            hits=defaultdict(dict)
            metrics[0].observe_match=lambda f,t,g,v,sw:hits[int(f)].__setitem__(int(g),(int(t),float(v),bool(sw)))
            res=metrics[0].eval_sequence(data)
            for k,j in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW'),('Frag','Frag')]:
                assert int(reference[scene,method][k])==int(res[j])
            owners={};totals=Counter()
            for frame in range(1,info['validation_frames']+1):
                hit=hits[frame];tp=len(hit);fn=len(data['gt_ids'][frame-1])-tp
                fp=len(data['tracker_ids'][frame-1])-tp;ids=sum(q[2] for q in hit.values())
                frame_audit.append(dict(sequence=scene,variant=method,frame=frame,
                    original_frame=info['first_original_frame']+frame-1,TP=tp,FN=fn,FP=fp,IDSW=ids,
                    lost_tracks_size_held=size_count[scene,method,frame]))
                totals.update(FN=fn,FP=fp,IDSW=ids)
                for gid,(tid,ov,sw) in hit.items():
                    e=event_lookup[scene,method,frame,tid];prev=owners.get(tid)
                    label='unanchored_TP' if prev is None else 'same_previous_GT' if prev==gid else 'cross_GT_owner_change'
                    association_rows.append(dict(sequence=scene,variant=method,frame=frame,
                        original_frame=info['first_original_frame']+frame-1,track_id=tid,gt_id=gid,
                        stage=e['stage'],matching_size_source=e.get('matching_size_source','birth'),
                        box_GT_IoU=ov,IDSW=sw,previous_GT=prev if prev is not None else '',owner_outcome=label))
                    owners[tid]=gid
            for k in ['FN','FP','IDSW']:assert totals[k]==int(reference[scene,method][k])
            for q in targets:
                if q['sequence']!=scene:continue
                f=int(q['frame']);g=int(q['current_GT']);anchor=f-int(q['matched_output_gap'])-1
                old,new=hits[anchor].get(g),hits[f].get(g)
                label=('anchor_and_return_unmatched' if old is None and new is None else
                       'anchor_unmatched' if old is None else 'return_unmatched' if new is None else
                       'same_ID' if old[0]==new[0] else 'changed_ID')
                subgroup.append(dict(case_id=q['case_id'],sequence=scene,variant=method,gt_id=g,
                    anchor_frame=anchor,anchor_original_frame=info['first_original_frame']+anchor-1,
                    return_frame=f,return_original_frame=info['first_original_frame']+f-1,
                    anchor_track_id=old[0] if old else '',return_track_id=new[0] if new else '',
                    outcome=label,return_stage=event_lookup[scene,method,f,new[0]]['stage'] if new else '',
                    caution='Retrospective E2-selected subgroup; raw IDs compared only within each model at fixed GT anchor/return frames'))
    assert len(subgroup)==52 and len(frame_audit)==5304
    write(OUT/'frame_audit.csv',frame_audit);write(OUT/'all_CLEAR_matches.csv',association_rows)
    write(OUT/'selected26_fixed_anchor_outcomes.csv',subgroup)
    write(OUT/'selected26_summary.csv',[dict(variant=m,**dict(Counter(q['outcome'] for q in subgroup if q['variant']==m))) for m in METHODS])
    ss=Counter((q['variant'],q['stage']) for q in association_rows if q['IDSW'])
    write(OUT/'IDSW_by_stage.csv',[dict(variant=m,stage=s,IDSW=ss[m,s]) for m in METHODS for s in ['high','low','confirmation','recovery','birth']])


if __name__=='__main__':main()

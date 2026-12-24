"""Professor feedback: state/context-dependent low-score threshold, fixed detector."""
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('remaining_feedback_context',ROOT/'professor_aligned_study/run_study.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
m=c.m;OUT=HERE/'results'
CONFIGS={'fixed010':'fixed-010','fixed015':'fixed-015','recency_adaptive':'adaptive','context_adaptive':'adaptive'}
OLD={'fixed010':'iou010','fixed015':'iou015','recency_adaptive':'iou_adaptive'}
MARGIN=.10

def eligibility(overlap,scores,floors):
    """Return pair threshold/ambiguity from a fixed .10, IoU .50 candidate graph."""
    candidates=(overlap>=.50)&(scores[None]>=.10)
    masked=np.where(candidates,overlap,0.)
    n,k=overlap.shape
    row_best=masked.argmax(axis=1);col_best=masked.argmax(axis=0)
    row_sorted=np.sort(masked,axis=1);col_sorted=np.sort(masked,axis=0)
    row_margin=row_sorted[:,-1]-(row_sorted[:,-2] if k>1 else 0.)
    col_margin=col_sorted[-1]-(col_sorted[-2] if n>1 else 0.)
    mutual=(np.arange(k)[None]==row_best[:,None])&(np.arange(n)[:,None]==col_best[None])
    clear=mutual&(row_margin[:,None]>=MARGIN-1e-12)&(col_margin[None]>=MARGIN-1e-12)
    lower=(np.asarray(floors)[:,None]<=.10)&clear
    thresholds=np.where(lower,.10,.15)
    allowed=candidates&(scores[None]>=thresholds)
    return allowed,thresholds,row_margin,col_margin,clear

def create(name,fps):
    spec=importlib.util.spec_from_file_location('feedback_core_'+name,m.PROJECT/'tracker.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    plain=module.assign;owner=[];events=[];rejected=[]
    def assign(tracks,dets,predictions,min_iou,min_scores):
        baseline=plain(tracks,dets,predictions,min_iou,min_scores)
        if name!='context_adaptive' or min_iou!=.50 or not tracks or not dets:return baseline
        overlap=module.iou_matrix(np.stack([predictions[t.id] for t in tracks]),np.stack([d.xyxy for d in dets]))
        scores=np.array([d.score for d in dets])
        allowed,thresholds,rm,cm,clear=eligibility(overlap,scores,min_scores)
        reward=np.where(allowed,min(len(tracks),len(dets))+1+overlap,0.)
        rows,cols=linear_sum_assignment(reward,maximize=True)
        pairs=[(int(i),int(j)) for i,j in zip(rows,cols,strict=True) if allowed[i,j]]
        def record(i,j):
            return dict(frame=owner[0].frame,track_id=tracks[i].id,score=dets[j].score,iou=float(overlap[i,j]),
                effective_threshold=float(thresholds[i,j]),frames_since_high=owner[0].frame-tracks[i].last_high,
                row_margin=float(rm[i]),column_margin=float(cm[j]),mutual_clear=bool(clear[i,j]))
        events.extend(record(i,j) for i,j in pairs)
        rejected.extend(record(i,j) for i,j in baseline if not allowed[i,j])
        return pairs
    module.assign=assign
    tracker=module.Tracker(CONFIGS[name],buffer=fps,birth_threshold=.60,confirmation_floor=.60,low_recovery_gap=0)
    owner.append(tracker);tracker.selected_low=events;tracker.baseline_pairs_filtered=rejected
    return tracker

def controls():
    ok,th,_,_,_=eligibility(np.array([[.8]]),np.array([.12]),[.10]);assert ok[0,0] and th[0,0]==.10
    ok,th,_,_,_=eligibility(np.array([[.8]]),np.array([.12]),[.15]);assert not ok[0,0] and th[0,0]==.15
    ok,th,_,_,_=eligibility(np.array([[.8,.75]]),np.array([.12,.12]),[.10]);assert not ok.any()
    ok,_,_,_,_=eligibility(np.array([[.8],[.75]]),np.array([.12]),[.10,.10]);assert not ok.any()
    ok,_,_,_,_=eligibility(np.array([[.8,.75]]),np.array([.20,.20]),[.10]);assert ok.all()
    box=np.array([100.,100.,140.,200.])
    for name in CONFIGS:
        t=create(name,30)
        assert not t.update([m.original.Detection(box.copy(),.9)])
        assert t.update([m.original.Detection(box.copy(),.9)])[0].track_id==1
        assert t.update([m.original.Detection(box.copy(),.12)])[0].track_id==1 if name!='fixed015' else not t.update([m.original.Detection(box.copy(),.12)])
        t=create(name,30)
        for _ in range(4):assert not t.update([m.original.Detection(box.copy(),.2)])
    return True

def main():
    assert controls();cv2.setNumThreads(2);m.verify_frozen_sources();OUT.mkdir(exist_ok=True)
    inputs=m.datasets()
    plan=dict(scope='Complete professor-feedback experiment: low-score FP suppression versus identity continuity through a state-dependent threshold. Same original YOLOX-S detector and own core tracker.',
        configs=CONFIGS,context_rule='Pair floor .10 only if last high match <=2 frames ago AND pair is mutual best IoU AND row/column best-vs-second margins >=.10; otherwise floor .15. Scores >=.15 remain eligible at IoU .50.',
        competition_graph='All current active confirmed tracks and current low detections with score >=.10 and IoU >=.50, before the new floor. Missing second candidate treated as IoU zero; ties ambiguous. Margins use 1e-12 tolerance.',
        intervention='Only active-confirmed low-stage eligible pairs. High association, Kalman Q/R, lifecycle, detector, initialization and retention unchanged. No recovery, appearance or new detector.',
        controls='Fixed .10, fixed .15, prior recency adaptive; every full-scene export must match archived professor-aligned controls exactly. Reuse their audited metrics only after exact export checks.',
        hypothesis='Context gating of the .10-.15 band reduces FP relative to recency adaptive without degrading IDF1/HOTA; additionally report IDSW/Frag/FN, not just one favorable metric.',
        parameters='One fixed IoU margin .10, no sweep. Exploratory rule designed after prior failure analysis; no statistical noninferiority claim.',
        data='All 7 MOT17 primary and 4 MOT20 supplemental scenes, previously inspected development data. MOT20 is not independent validation.',
        GT='Offline evaluation/outcome labelling only; never used for threshold decisions.',
        professor_mapping={'core_code':'Existing independent OpenCV/YOLO/Kalman/IoU implementation with isolated new matching rule',
            'low_score_FP':'Primary comparison context vs recency adaptive; fixed controls quantify FP/FN tradeoff',
            'uncertainty':'Euclidean/Mahalanobis requirement already studied separately; no extra motion gate added here',
            'adaptive_threshold':'Track recency and matching ambiguity set .10/.15 pair floor'},
        frames={b:sum(i['frames'] for i in infos) for b,_,infos in inputs},
        sources={str(p):m.study.sha256(p) for p in (Path(__file__),m.PROJECT/'tracker.py',m.PROJECT/'demo.py',c.BASE/'run_corrected.py',c.BASE/'identity_safe.py')})
    target=OUT/'plan.json'
    if target.exists():assert json.loads(target.read_text())==plan
    else:m.study.save_json(target,plan)
    prior=list(csv.DictReader((ROOT/'professor_aligned_study/results/metrics.csv').open()))
    allrows=[];selected=[];rejected=[];checks={}
    for benchmark,root,infos in inputs:
        for info in infos:
            scene=info['name'];cache=root/'cache'/(scene+'.npz');metadata=json.loads(cache.with_suffix('.json').read_text())
            assert m.study.sha256(cache)==metadata['cache_sha256']
            with np.load(cache) as d:boxes,offsets=d['boxes'],d['offsets']
            assert len(offsets)==info['frames']+1
            for name in CONFIGS:
                tracker=create(name,info['fps']);rows=[]
                for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    obs=tracker.update([m.original.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]])
                    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                    for o in obs:
                        x,y,r,bottom=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
                path=OUT/benchmark/'trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
                m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=m.study.sha256(path),cache_sha256=metadata['cache_sha256']))
                if name in OLD:
                    reference=ROOT/'professor_aligned_study/results'/benchmark/'trackers'/OLD[name]/'data'/(scene+'.txt')
                    assert path.read_bytes()==reference.read_bytes(),(benchmark,scene,name)
                    checks[f'{benchmark}/{scene}/{name}']=True
                selected.extend(dict(benchmark=benchmark,sequence=scene,**r) for r in tracker.selected_low)
                rejected.extend(dict(benchmark=benchmark,sequence=scene,**r) for r in tracker.baseline_pairs_filtered)
            print(benchmark,scene,'four variants replayed; three original controls exact',flush=True)
        m.VARIANTS=('context_adaptive',)
        allrows.extend(c.evaluation.evaluate(OUT,benchmark,root,infos))
        for name,old in OLD.items():allrows.extend(dict(r,variant=name) for r in prior if r['benchmark']==benchmark and r['variant']==old)
        c.write(OUT/'metrics.csv',allrows);c.write(OUT/'combined_metrics.csv',[r for r in allrows if r['sequence']=='COMBINED_SEQ'])
        c.write(OUT/'selected_low.csv',selected);c.write(OUT/'filtered_recency_pairs.csv',rejected)
    assert len(allrows)==52 and len(checks)==33
    for r in allrows:
        assert 0<=float(r['IDF1'])<=100 and 0<=float(r['HOTA'])<=100
        assert np.isclose(float(r['IDF1']),200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFP'])+int(r['IDFN'])))
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json',dict(synthetic_context_controls=True,all_33_original_control_exports_exact=checks,
        no_GT_in_tracking=True,unique_outputs=True,audited_identity=True,original_sources_unchanged=True,metric_rows=52,combined_rows=8))
    for r in allrows:
        if r['sequence']=='COMBINED_SEQ':print(r,flush=True)

if __name__=='__main__':main()

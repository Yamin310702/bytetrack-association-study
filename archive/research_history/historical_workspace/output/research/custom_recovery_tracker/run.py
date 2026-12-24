"""Three-method fixed-.10 recovery study with pretrained shared YOLOX-S caches."""
from collections import Counter
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'professor_aligned_study'
spec=importlib.util.spec_from_file_location('recovery_study_context',PARENT/'run_study.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
m=c.m
spec=importlib.util.spec_from_file_location('student_recovery_tracker',HERE/'tracker.py')
custom=importlib.util.module_from_spec(spec);sys.modules[spec.name]=custom;spec.loader.exec_module(custom)
OUT=HERE/'results'

def signature(observations):
    return [(o.track_id,tuple(o.detection.xyxy),o.detection.score,o.stage) for o in observations]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',choices=('check','run'),default='run')
    args=parser.parse_args();assert custom.controls();m.verify_frozen_sources()
    cv2.setNumThreads(2);inputs=m.datasets();OUT.mkdir(exist_ok=True)
    plan=dict(variants=list(custom.VARIANTS),scope='All 7 MOT17 and 4 MOT20 inspected training scenes; exploratory development comparison, not independent validation.',
        detector='Frozen pretrained OpenCV Zoo YOLOX-S, original .10 detection caches; no retraining or inference change.',
        shared='Fixed low floor .10, high .60, high IoU .30, active-low IoU .50, original Kalman Q/R, high births and next-frame high confirmation, one-second retention.',
        intervention='Only a final recovery stage, after high and active-low matching, for confirmed tracks with exactly one intervening missed frame and unused low detections.',
        methods=dict(baseline='No extra recovery',recovery_iou='Recovery IoU >=.50',recovery_mahalanobis='Same recovery plus center d^2 <=5.991464547 using S=H P_pre H^T+R'),
        uncertainty='Nominal 2D chi-square .95 gate; original heuristic Q/R, no calibrated coverage claim.',
        source='AI-assisted student custom tracker; not official ByteTrack or a new trained detector.',
        controls='Every baseline and IoU recovery frame compared to independent original Tracker with low_recovery_gap=0/1. Baseline export must exactly match professor-aligned iou010.',
        frames={b:sum(i['frames'] for i in infos) for b,_,infos in inputs},
        sources={str(f):m.study.sha256(f) for f in (Path(__file__),HERE/'tracker.py',m.PROJECT/'tracker.py',m.PROJECT/'demo.py',c.BASE/'run_corrected.py',c.BASE/'identity_safe.py')})
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan,'Protocol changed; use a new study folder.'
    else:m.study.save_json(path,plan)
    if args.step=='check':print('PASS: synthetic recovery, gap limit and covariance controls; inputs ready.',flush=True);return
    allrows=[];events=[];stages=[];checks={}
    for benchmark,root,infos in inputs:
        for info in infos:
            scene=info['name'];cache=root/'cache'/(scene+'.npz')
            meta=json.loads(cache.with_suffix('.json').read_text());assert m.study.sha256(cache)==meta['cache_sha256']
            with np.load(cache) as data:boxes,offsets=data['boxes'],data['offsets']
            assert len(offsets)==info['frames']+1
            for name in custom.VARIANTS:
                tracker=custom.Tracker(name,buffer=info['fps'])
                control=m.original.Tracker('fixed-010',buffer=info['fps'],low_recovery_gap=int(name=='recovery_iou')) if name!='recovery_mahalanobis' else None
                rows=[];counts=Counter();stats=Counter()
                for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    detections=[custom.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]]
                    obs=tracker.update(detections)
                    if control is not None:assert signature(obs)==signature(control.update(detections)),(benchmark,scene,name,frame)
                    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                    for o in obs:
                        x,y,r,bottom=o.detection.xyxy
                        rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1]);counts[o.stage]+=1
                    stats.update(tracker.recovery_statistics)
                    events.extend(dict(benchmark=benchmark,sequence=scene,variant=name,**e) for e in tracker.recovery_events)
                target=OUT/benchmark/'trackers'/name/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
                m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=m.study.sha256(target),cache_sha256=meta['cache_sha256']))
                if name=='baseline':assert target.read_bytes()==(PARENT/'results'/benchmark/'trackers/iou010/data'/(scene+'.txt')).read_bytes()
                checks[f'{benchmark}/{scene}/{name}']=dict(original_frame_control=control is not None,outputs_unique=True)
                stages.append(dict(benchmark=benchmark,sequence=scene,variant=name,**{k:counts[k] for k in ('high','low','recovery')},**stats))
            print(benchmark,scene,'three methods replayed; independent baseline/IoU controls exact',flush=True)
        m.VARIANTS=custom.VARIANTS
        allrows.extend(c.evaluation.evaluate(OUT,benchmark,root,infos))
        c.write(OUT/'metrics.csv',allrows)
        c.write(OUT/'combined_metrics.csv',[r for r in allrows if r['sequence']=='COMBINED_SEQ'])
        c.write(OUT/'recovery_events.csv',events);c.write(OUT/'stage_counts.csv',stages)
    assert len(allrows)==39
    for r in allrows:
        assert 0<=r['IDF1']<=100 and 0<=r['HOTA']<=100
        assert np.isclose(r['IDF1'],200*r['IDTP']/(2*r['IDTP']+r['IDFP']+r['IDFN']))
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json',dict(synthetic_controls=True,scene_controls=checks,all_11_baselines_exact=True,
        all_11_iou_recovery_replays_match_original=True,audited_identity=True,unique_outputs=True,
        frozen_original_sources_unchanged=True,metric_rows=39,combined_rows=6))
    for r in allrows:
        if r['sequence']=='COMBINED_SEQ':print(r,flush=True)

if __name__=='__main__':main()

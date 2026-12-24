"""Replay six fixed floors and two adaptive controls on the same .08 cache.

This is an explicit extension of the frozen four-method experiment, requested
after its completion. Existing audited metrics are reused only after exact
prediction-file equality, never based on similar aggregate scores.
"""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('remaining_study_eight_method_context',HERE/'run.py')
experiment=importlib.util.module_from_spec(spec);sys.modules[spec.name]=experiment;spec.loader.exec_module(experiment)
c=experiment.c;m=experiment.m
SOURCE=HERE.parent/'threshold_008_study/results'
OUT=HERE/'results/all_six_comparison'
FLOORS={'fixed008':.08,'fixed010':.10,'fixed012':.12,'fixed0125':.125,'fixed013':.13,'fixed015':.15}
NAMES=(*FLOORS,'recency_adaptive','context_adaptive')

def main():
    cv2.setNumThreads(2);assert experiment.controls();m.verify_frozen_sources()
    OUT.mkdir(parents=True,exist_ok=True)
    core_path=HERE.parent/'threshold_008_study/core_tracker_008.py'
    spec=importlib.util.spec_from_file_location('eight_method_fixed_core',core_path)
    core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
    files=(Path(__file__),HERE/'run.py',core_path,SOURCE/'metrics.csv',HERE/'results/metrics.csv')
    plan=dict(reason='User requested all six defined confidence floors after the four-method experiment.',
        methods=NAMES,fixed_floors=FLOORS,adaptive='Same .10/.15 policies as the frozen four-method study; this extension does not sweep adaptive-policy parameters.',
        data='All 11 complete scenes, 14247 frames; common original-model .08 detection cache for all eight methods.',
        controls='All 88 replay exports must match their independently evaluated archived source exports exactly before metric reuse.',
        evaluation='Reuse audited metrics only after exact prediction equality and matching GT/protocol; original source models/caches verified by hashes.',
        scope='Previously inspected development data; per-scene/dataset best settings are retrospective, not held-out recommendations.',
        sources={str(p):m.study.sha256(p) for p in files})
    plan=json.loads(json.dumps(plan));p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:m.study.save_json(p,plan)
    refs={}
    for source in (SOURCE/'metrics.csv',HERE/'results/metrics.csv'):
        for row in csv.DictReader(source.open()):
            if row['variant'] in NAMES:
                key=(row['benchmark'],row['sequence'],row['variant'])
                if key in refs:
                    for field in ('FP','FN','IDSW','Frag','IDF1','HOTA','IDTP','IDFN','IDFP'):
                        assert abs(float(refs[key][field])-float(row[field]))<1e-9
                refs[key]=row
    checks={};cache_checks={};stage_rows=[]
    for benchmark,root,infos in m.datasets():
        for info in infos:
            scene=info['name'];cache=SOURCE/benchmark/'cache'/(scene+'.npz')
            meta=json.loads(cache.with_suffix('.json').read_text())
            assert m.study.sha256(cache)==meta['cache_sha256']
            old=root/'cache'/(scene+'.npz')
            assert m.study.sha256(old)==json.loads(old.with_suffix('.json').read_text())['cache_sha256']
            with np.load(cache) as d:boxes,offsets=d['boxes'],d['offsets']
            with np.load(old) as d:oldboxes,oldoffsets=d['boxes'],d['offsets']
            assert len(offsets)==info['frames']+1
            for a,b,x,y in zip(offsets[:-1],offsets[1:],oldoffsets[:-1],oldoffsets[1:],strict=True):
                frame=boxes[a:b];assert np.array_equal(frame[frame[:,4]>=.10],oldboxes[x:y])
            cache_checks[benchmark+'/'+scene]=True
            for name in NAMES:
                if name in FLOORS:
                    floor=FLOORS[name]
                    class Fixed(core.Tracker):
                        def score_floor(self,track):return floor
                    tracker=Fixed('fixed-010',buffer=info['fps'],birth_threshold=.60,confirmation_floor=.60,low_recovery_gap=0)
                else:tracker=experiment.create(name,info['fps'])
                rows=[];high=low=0
                for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    observations=tracker.update([m.original.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]])
                    assert len({o.track_id for o in observations})==len(observations)
                    assert len({id(o.detection) for o in observations})==len(observations)
                    for o in observations:
                        x,y,r,bottom=o.detection.xyxy
                        rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
                        high+=o.stage=='high';low+=o.stage=='low'
                target=OUT/benchmark/'trackers'/name/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
                source=(SOURCE if name in FLOORS else HERE/'results')/benchmark/'trackers'/name/'data'/(scene+'.txt')
                assert m.study.sha256(source)==json.loads(source.with_suffix('.json').read_text())['prediction_sha256']
                assert target.read_bytes()==source.read_bytes(),(scene,name)
                checks[benchmark+'/'+scene+'/'+name]=True
                m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=m.study.sha256(target),cache_sha256=meta['cache_sha256'],exact_audited_reference=str(source)))
                stage_rows.append(dict(benchmark=benchmark,sequence=scene,variant=name,high_outputs=high,low_outputs=low))
            print(benchmark,scene,'all eight methods replayed; exact audited references',flush=True)
    rows=[refs[key] for key in sorted(refs)];assert len(rows)==104 and len(checks)==88
    for row in rows:
        assert np.isclose(float(row['IDF1']),200*int(row['IDTP'])/(2*int(row['IDTP'])+int(row['IDFN'])+int(row['IDFP'])),rtol=0,atol=1e-10)
        if row['sequence']=='COMBINED_SEQ':
            scenes=[r for r in rows if r['benchmark']==row['benchmark'] and r['variant']==row['variant'] and r['sequence']!='COMBINED_SEQ']
            for key in ('FP','FN','IDSW','Frag','IDTP','IDFN','IDFP','low_visibility_gt','low_visibility_matched'):
                assert int(row[key])==sum(int(r[key]) for r in scenes)
    c.write(OUT/'metrics.csv',rows)
    c.write(OUT/'combined_metrics.csv',[r for r in rows if r['sequence']=='COMBINED_SEQ'])
    c.write(OUT/'stage_counts.csv',stage_rows)
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json',dict(all_88_exports_exact=checks,common_cache_010_plus_exact=cache_checks,
        shared_008_cache_for_all=True,unique_outputs=True,audited_identity=True,combined_count_sums=True,
        rows=104,combined_rows=16,original_sources_unchanged=True))
    print('PASS: six fixed floors + two adaptive methods; 104 audited metric rows.',flush=True)

if __name__=='__main__':main()

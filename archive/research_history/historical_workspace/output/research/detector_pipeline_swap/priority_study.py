"""Priority then score-fusion on the same archived MOT detector and GT windows."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('priority_study_context',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
spec=importlib.util.spec_from_file_location('priority_study_variants',HERE/'priority.py')
p=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p;spec.loader.exec_module(p)
CONFIGS={'confirmed_first':dict(priority=True,score_fusion=False),'confirmed_first_score':dict(priority=True,score_fusion=True)}

def records(obs):return [(o.track_id,tuple(o.detection.xyxy),o.detection.score,o.stage) for o in obs]

def main():
    assert p.controls()
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    infos=[dict(name=s,frames=i['validation_frames'],fps=i['fps']) for s,i in split.items()]
    work=c.OUT/'inputs/mot_ablation_pipeline'
    plan=dict(scope='Sequential exploratory tracker ablations after detector-pipeline comparison. Same previously inspected MOT17 half-val frames, same normalized MOT detector boxes.',
        variants=CONFIGS,baseline='mot_ablation_pipeline: same custom tracker, joint confirmed/tentative high matching, IoU reward.',
        priority='Confirmed tracks reserve high boxes first; tentative tracks take leftovers. Both keep high IoU .30 and score .60.',
        score='Compared to confirmed_first only, high-stage secondary Hungarian reward becomes IoU*detector_score; eligible pair count remains first priority, hard IoU and confidence thresholds unchanged. Low stage unchanged.',
        unchanged='No extra recovery, low births, threshold tuning, new Q/R or appearance.',
        controls='Reimplemented priority=False/score=False path must reproduce original custom tracker on every frame and match all original MOT-pipeline baseline exports.',
        sources={str(f):c.m.study.sha256(f) for f in (Path(__file__),HERE/'priority.py',c.m.PROJECT/'tracker.py')},
        reference='https://github.com/ifzhang/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/yolox/tracker/matching.py')
    target=c.OUT/'priority_plan.json'
    if target.exists():assert json.loads(target.read_text())==plan
    else:c.m.study.save_json(target,plan)
    checks={}
    for info in infos:
        scene=info['name'];cache=work/'cache'/(scene+'.npz')
        with np.load(cache) as d:boxes,offsets=d['boxes'],d['offsets']
        for name,config in {'identity_control':dict(priority=False,score_fusion=False),**CONFIGS}.items():
            tracker=p.Tracker(buffer=info['fps'],**config)
            old=c.m.original.Tracker('fixed-010',buffer=info['fps']) if name=='identity_control' else None
            rows=[]
            for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                ds=[p.base.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]]
                obs=tracker.update(ds)
                if old is not None:assert records(obs)==records(old.update(ds))
                assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                for o in obs:
                    x,y,r,bottom=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
            if name=='identity_control':
                import io
                f=io.StringIO(newline='');csv.writer(f).writerows(rows)
                expected=c.OUT/'MOT17/trackers/mot_ablation_pipeline/data'/(scene+'.txt')
                assert f.getvalue().encode()==expected.read_bytes();checks[scene]=True
            else:
                target=c.OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
                c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(cache)))
        print(scene,'priority variants replayed; original baseline control exact',flush=True)
    c.m.VARIANTS=tuple(CONFIGS)
    rows=c.c.evaluation.evaluate(c.OUT,'MOT17',work,infos)
    c.c.write(c.OUT/'priority_metrics.csv',rows)
    c.m.study.save_json(c.OUT/'priority_checks.json',dict(synthetic_controls=True,all_7_baseline_exports_exact=checks,
        same_GT_and_inputs=True,unique_outputs=True,audited_identity=True,metric_rows=len(rows)))
    for r in rows:
        if r['sequence']=='COMBINED_SEQ':print(r)

if __name__=='__main__':main()

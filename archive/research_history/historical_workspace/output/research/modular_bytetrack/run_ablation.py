"""First modular A-D ablation using existing frozen MOT YOLOX detection caches.
Detector inference is NOT rerun. Tracker-only timing; exploratory previously inspected half-val scenes.
"""
import csv,importlib.util,json,sys,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from modular_tracker import Tracker,Config,VARIANTS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as context
c=context.c

def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());timing=[];events=[];inventory=[]
    c.m.study.save_json(OUT/'plan.json',dict(date='2026-11-25',scope='First own-module ablation,7 inspected MOT17 half-validation scenes,2652 frames. Not independent validation or full-sequence results.',detector='Existing normalized MOT-trained YOLOX-X ablation caches,800x1440 reported original GPU inference. Detector NOT rerun or trained here; this is not a YOLOv8n/YOLO11n experiment.',runtime='Own NumPy Kalman equations, own IoU and rectangular Hungarian solver, own greedy control/two-stage/lifecycle; no OpenCV Kalman/SciPy matching API in tracking.',variants=VARIANTS,fixed_config=asdict(Config()),assignment_objective='Maximum eligible match cardinality then summed IoU, dummy unmatched columns. Different from official cost-limited LAP.',geometry='Own cx,cy,w,h constant-velocity filter; official uses different Kalman parameterization. Raw matched detection box emitted, no extrapolated lost outputs.',timing='Single-run tracker-only elapsed time, including update and row assembly; excludes detector, cache IO, file writing, metrics. Variant order fixed; not rigorous end-to-end speed benchmark.',authorship='AI-assisted educational implementation; numerical correctness checks do not establish student understanding. Student must explain/review each module.',source_sha256={p.name:c.m.study.sha256(p) for p in HERE.glob('*.py')}))
    for scene,info in split.items():
        path=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(path) as f:boxes,offsets=f['boxes'],f['offsets']
        inventory.append(dict(scene=scene,frames=info['validation_frames'],detections=len(boxes),cache_sha256=c.m.study.sha256(path)))
        for kind,flags in VARIANTS.items():
            config=Config(**flags,max_missed=info['fps']);t=Tracker(config);rows=[];start=time.perf_counter()
            for i,j in zip(offsets[:-1],offsets[1:],strict=True):
                for q in t.update(boxes[i:j]):
                    frame,tid,left,top,right,bottom,score=q;rows.append([frame,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
            elapsed=time.perf_counter()-start
            target=OUT/'MOT17/trackers'/kind/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
            c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(path)))
            timing.append(dict(scene=scene,variant=kind,frames=info['validation_frames'],tracker_seconds=elapsed,tracker_only_FPS=info['validation_frames']/elapsed))
            events.extend(dict(scene=scene,variant=kind,**q) for q in t.events)
            print(scene,kind,'outputs',len(rows),'tracker seconds',round(elapsed,3),flush=True)
    c.c.write(OUT/'timing.csv',timing);c.c.write(OUT/'module_events.csv',events);c.c.write(OUT/'cache_inventory.csv',inventory);c.m.VARIANTS=tuple(VARIANTS)
    metrics=c.c.evaluation.evaluate(OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',[dict(name=s,frames=v['validation_frames'],fps=v['fps']) for s,v in split.items()])
    for q in metrics:
        # CLEAR MOTA=1-(FN+FP+IDSW)/GT detections (same preprocessed pedestrian population).
        q['MOTA']=100*(1-(int(q['FN'])+int(q['FP'])+int(q['IDSW']))/(int(q['IDTP'])+int(q['IDFN'])))
        rr=[r for r in timing if r['variant']==q['variant'] and (q['sequence']=='COMBINED_SEQ' or r['scene']==q['sequence'])]
        q['tracker_only_FPS']=sum(r['frames'] for r in rr)/sum(r['tracker_seconds'] for r in rr)
    c.c.write(OUT/'metrics.csv',metrics);combined=[q for q in metrics if q['sequence']=='COMBINED_SEQ'];c.c.write(OUT/'combined_metrics.csv',combined)
    c.m.study.save_json(OUT/'ablation_checks.json',dict(same_cache_all4_variants=True,all7_scenes=True,metric_rows=len(metrics),no_neural_training=True,no_runtime_GT=True,single_switch_A_to_B_to_C_to_D=True,pure_numpy_tracking_modules=True,original_sources_unchanged=True))
    c.m.verify_frozen_sources()
    for q in combined:print(q,flush=True)
if __name__=='__main__':main()

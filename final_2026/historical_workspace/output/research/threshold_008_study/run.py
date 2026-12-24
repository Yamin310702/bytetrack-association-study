"""Lower detector/tracker floor to .08; compare six thresholds on common caches."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import difflib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'threshold_sweep'
spec=importlib.util.spec_from_file_location('six_floor_parent', OLD/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
m=c.m
OUT=HERE/'results'
MODEL=m.PROJECT/'models/object_detection_yolox_2022nov.onnx'
FLOORS={'fixed008':.08, **c.FLOORS}
ADAPTER=HERE/'core_tracker_008.py'

def prepare_adapter():
    source=(m.PROJECT/'tracker.py').read_text()
    before='low = [d for d in detections if 0.10 <= d.score < 0.60]'
    after='low = [d for d in detections if 0.08 <= d.score < 0.60]'
    assert source.count(before)==1
    patched=source.replace(before,after)
    if ADAPTER.exists(): assert ADAPTER.read_text()==patched
    else: ADAPTER.write_text(patched)
    (HERE/'core_change.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),patched.splitlines(True),fromfile='frozen_original_tracker.py',tofile='core_tracker_008.py')))
    spec=importlib.util.spec_from_file_location('threshold_008_core', ADAPTER)
    core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
    return core

class Detector008:
    """Same YOLOX adapter as demo.py; only .08 score masks/NMS score floor differ."""
    def __init__(self):
        self.net=cv2.dnn.readNetFromONNX(str(MODEL))
        coordinates,strides=[],[]
        for stride in (8,16,32):
            y,x=np.indices((640//stride,640//stride))
            coordinates.append(np.stack((x.ravel(),y.ravel()),axis=1))
            strides.append(np.full((x.size,1),stride))
        self.grid=np.concatenate(coordinates);self.strides=np.concatenate(strides)

    def detect(self,frame):
        height,width=frame.shape[:2]
        scale=min(640/width,640/height)
        image=cv2.resize(frame,(int(width*scale),int(height*scale)))
        padded=np.full((640,640,3),114,np.uint8)
        padded[:image.shape[0],:image.shape[1]]=image
        self.net.setInput(cv2.dnn.blobFromImage(padded,swapRB=True))
        raw=self.net.forward()
        assert raw.shape==(1,len(self.grid),85)
        raw=raw[0]
        classes=raw[:,5:].argmax(axis=1)
        confidence=raw[:,4]*raw[:,5]
        eligible=(classes==0)&(confidence>=.08)
        if not eligible.any():return np.empty((0,5),dtype=float)
        scores=confidence[eligible]
        center=(raw[eligible,:2]+self.grid[eligible])*self.strides[eligible]
        size=np.exp(raw[eligible,2:4])*self.strides[eligible]
        xyxy=np.c_[center-size/2,center+size/2]/scale
        xywh=np.c_[xyxy[:,:2],xyxy[:,2:]-xyxy[:,:2]]
        keep=np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(),scores.tolist(),.079999,.50)).reshape(-1)
        return np.c_[xyxy[keep],scores[keep]]

def cache_paths(benchmark,scene):
    p=OUT/benchmark/'cache'/(scene+'.npz')
    return p,p.with_suffix('.json')

def signature(info):
    return dict(scene=info['name'],frames=info['frames'],minimum_score=.08,nms_iou=.50,
        model_sha256=m.study.sha256(MODEL),inventory_sha256=info['inventory_sha256'],
        opencv=cv2.__version__,adapter_sha256=m.study.sha256(Path(__file__)),input_size=[640,640])

def load_cache(benchmark,info):
    p,meta=cache_paths(benchmark,info['name'])
    record=json.loads(meta.read_text())
    assert record['signature']==signature(info) and m.study.sha256(p)==record['cache_sha256']
    with np.load(p,allow_pickle=False) as d:boxes,offsets=d['boxes'],d['offsets']
    assert boxes.ndim==2 and boxes.shape[1]==5 and len(offsets)==info['frames']+1
    assert offsets[0]==0 and offsets[-1]==len(boxes) and np.all(np.diff(offsets)>=0)
    assert np.isfinite(boxes).all() and np.all(boxes[:,2:4]>boxes[:,:2])
    assert np.all((boxes[:,4]>=.08-1e-7)&(boxes[:,4]<=1))
    return boxes,offsets

def detect_scene(task):
    benchmark,root,info=task
    cv2.setNumThreads(2)
    p,meta=cache_paths(benchmark,info['name'])
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and meta.exists():
        load_cache(benchmark,info)
        print(info['name'],'validated .08 cache reused',flush=True)
        return
    detector=Detector008()
    # A .08 cache should preserve every .10+ detection after greedy score-sorted NMS.
    # Compare every frame numerically against the original cache and record any drift.
    oldpath=Path(root)/'cache'/(info['name']+'.npz')
    oldmeta=json.loads(oldpath.with_suffix('.json').read_text())
    assert m.study.sha256(oldpath)==oldmeta['cache_sha256']
    with np.load(oldpath) as d:oldboxes,oldoffsets=d['boxes'],d['offsets']
    rows,offsets=[],[0]
    exact=0;max_delta=0.;added=0;count_mismatch=0;max_score_delta=0.
    start_time=time.monotonic()
    for frame in range(1,info['frames']+1):
        image=Path(info['image_dir'])/f"{frame:06}{info['extension']}"
        pixels=cv2.imread(str(image))
        assert pixels is not None and pixels.shape[:2]==(info['height'],info['width'])
        found=detector.detect(pixels)
        rows.extend(found.tolist());offsets.append(len(rows))
        added+=int(np.count_nonzero(found[:,4]<.10))
        previous=oldboxes[oldoffsets[frame-1]:oldoffsets[frame]]
        upper=found[found[:,4]>=.10]
        if upper.shape!=previous.shape:
            count_mismatch+=1
        elif np.array_equal(upper,previous):exact+=1
        elif len(upper):
            max_delta=max(max_delta,float(np.max(np.abs(upper[:,:4]-previous[:,:4]))))
            max_score_delta=max(max_score_delta,float(np.max(np.abs(upper[:,4]-previous[:,4]))))
        if frame%100==0 or frame==info['frames']:
            print(f"{benchmark} {info['name']}: .08 detection {frame}/{info['frames']} ({frame/(time.monotonic()-start_time):.1f} fps)",flush=True)
    temp=p.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,boxes=np.asarray(rows,dtype=float).reshape(-1,5),offsets=np.asarray(offsets,dtype=np.int64))
    temp.replace(p)
    m.study.save_json(meta,dict(signature=signature(info),cache_sha256=m.study.sha256(p),
        comparison_to_original=dict(exact_frames=exact,frames=info['frames'],count_mismatch_frames=count_mismatch,
            max_coordinate_delta=max_delta,max_score_delta=max_score_delta,added_below_010=added)))
    load_cache(benchmark,info)

def controls(core):
    for floor in FLOORS.values():
        class Fixed(core.Tracker):
            def score_floor(self,track):return floor
        box=np.array([100.,100.,140.,200.])
        for score,want in ((floor-1e-6,False),(floor,True),(floor+1e-6,True)):
            t=Fixed('fixed-010',buffer=30)
            assert not t.update([core.Detection(box.copy(),.9)])
            assert t.update([core.Detection(box.copy(),.9)])
            assert bool(t.update([core.Detection(box.copy(),score)]))==want
    t=core.Tracker('fixed-010')
    for _ in range(4):assert not t.update([core.Detection(box.copy(),.09)])
    return True

def replay(core,inputs):
    stages=[];comparisons={}
    for benchmark,root,infos in inputs:
        for info in infos:
            boxes,offsets=load_cache(benchmark,info)
            for name,floor in FLOORS.items():
                class Fixed(core.Tracker):
                    def score_floor(self,track):return floor
                tracker=Fixed('fixed-010',buffer=info['fps'],birth_threshold=.60,confirmation_floor=.60,low_recovery_gap=0)
                rows=[];high=low=0
                for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    obs=tracker.update([core.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]])
                    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                    for o in obs:
                        x,y,r,bottom=o.detection.xyxy
                        rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
                        high+=o.stage=='high';low+=o.stage=='low'
                target=OUT/benchmark/'trackers'/name/'data'/(info['name']+'.txt')
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
                cache,_=cache_paths(benchmark,info['name'])
                m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=m.study.sha256(target),cache_sha256=m.study.sha256(cache)))
                if name!='fixed008':
                    old=OLD/'results'/benchmark/'trackers'/name/'data'/(info['name']+'.txt')
                    comparisons[f'{benchmark}/{info["name"]}/{name}']=target.read_bytes()==old.read_bytes()
                stages.append(dict(benchmark=benchmark,sequence=info['name'],variant=name,threshold=floor,high_outputs=high,low_outputs=low))
            print(benchmark,info['name'],'six thresholds replayed',flush=True)
    c.c.write(OUT/'stage_counts.csv',stages)
    m.study.save_json(OUT/'replay_checks.json',dict(previous_five_exports_exact=comparisons,
        all_previous_five_exports_exact=all(comparisons.values()),unique_outputs=True))

def evaluate(inputs):
    # The auditor obtains caches from root/cache. Supply a read-only view with the
    # original GT/evaluation metadata and this study's fresh .08 cache.
    previous=list(csv.DictReader((OLD/'results/metrics.csv').open()))
    checks=json.loads((OUT/'replay_checks.json').read_text())
    allrows=[]
    for benchmark,root,infos in inputs:
        view=OUT/benchmark/'evaluation_input'
        view.mkdir(exist_ok=True)
        links={'cache':OUT/benchmark/'cache','gt':root/'gt','metrics.csv':root/'metrics.csv'}
        for name,target in links.items():
            link=view/name
            if not link.exists():link.symlink_to(target.resolve(),target_is_directory=target.is_dir())
        # Every unchanged export permits exact reuse of its existing audited metrics.
        # If inference drift changes any export, evaluate every threshold afresh.
        names=('fixed008',) if checks['all_previous_five_exports_exact'] else tuple(FLOORS)
        m.VARIANTS=names
        allrows.extend(c.c.evaluation.evaluate(OUT,benchmark,view,infos))
        if checks['all_previous_five_exports_exact']:
            allrows.extend(r.copy() for r in previous if r['benchmark']==benchmark)
        for r in allrows:r['threshold']=FLOORS[r['variant']]
        c.c.write(OUT/'metrics.csv',allrows)
        c.c.write(OUT/'combined_metrics.csv',[r for r in allrows if r['sequence']=='COMBINED_SEQ'])
    assert len(allrows)==78
    for r in allrows:
        assert 0<=float(r['HOTA'])<=100 and 0<=float(r['IDF1'])<=100
        assert np.isclose(float(r['IDF1']),200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFN'])+int(r['IDFP'])))
    checks.update(audited_identity=True,metric_rows=78,combined_rows=12,boundary_controls=True,frozen_sources_unchanged=True)
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json',checks)
    for r in allrows:
        if r['sequence']=='COMBINED_SEQ':print(r,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',choices=['check','detect','track','evaluate','all'],default='all')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    core=prepare_adapter();assert controls(core);m.verify_frozen_sources()
    inputs=m.datasets();OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(thresholds=FLOORS,frames={b:sum(i['frames'] for i in infos) for b,_,infos in inputs},
        detector_floor=.08,tracking_low_candidate_floor=.08,high_score=.60,high_iou=.30,low_iou=.50,
        unchanged='Original Kalman Q/R, lifecycle, high births/confirmation, no gap recovery, no appearance or motion gate.',
        scope='Previously inspected MOT17/MOT20 training development data, not held-out validation.',
        cache_policy='Fresh .08 detection caches, shared across all six thresholds. Original caches preserved.',
        evaluation='Audited rectangular identity evaluator. Reuse old five metrics only if all 55 scene exports match byte-for-byte; otherwise reevaluate all six.',
        sources={str(f):m.study.sha256(f) for f in (Path(__file__),ADAPTER,m.PROJECT/'tracker.py',m.PROJECT/'demo.py',MODEL,c.c.BASE/'run_corrected.py',c.c.BASE/'identity_safe.py')})
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan,'Protocol changed'
    else:m.study.save_json(path,plan)
    if args.step=='check':
        print('PASS: boundary controls and original-source checks. .08 detection rerun required for all 14247 frames.',flush=True);return
    if args.step in ('all','detect'):
        tasks=[(b,root,info) for b,root,infos in inputs for info in infos]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(detect_scene,t) for t in tasks]
            for future in as_completed(futures):future.result()
    cv2.setNumThreads(2)
    if args.step in ('all','track'):replay(core,inputs)
    if args.step in ('all','evaluate'):evaluate(inputs)

if __name__=='__main__':main()

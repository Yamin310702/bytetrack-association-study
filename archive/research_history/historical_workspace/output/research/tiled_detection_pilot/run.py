"""Predeclared detector-only pilot: same YOLOX-S, full frame plus four crops."""
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('tile_pilot_context',ROOT/'professor_aligned_study/run_study.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
m=c.m
sys.path.insert(0,str(m.PROJECT))
from demo import YoloXDetector
OUT=HERE/'results'
METHODS=('full_frame','full_plus_4_tiles')

def xyxy(boxes):
    result=boxes.copy()
    np.add(boxes[:,0],boxes[:,2],out=result[:,2]);np.add(boxes[:,1],boxes[:,3],out=result[:,3])
    return result

def xywh(boxes):
    result=boxes.copy();np.subtract(boxes[:,2:],boxes[:,:2],out=result[:,2:]);return result

def iou(a,b):
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    left=np.maximum(a[:,None,:2],b[None,:,:2]);right=np.minimum(a[:,None,2:],b[None,:,2:])
    wh=np.empty_like(left);np.subtract(right,left,out=wh);np.maximum(wh,0,out=wh)
    inter=wh[:,:,0]*wh[:,:,1]
    aa=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]);bb=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    union=np.empty_like(inter);np.add(aa[:,None],bb[None,:],out=union);np.subtract(union,inter,out=union)
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)

def fuse(full,extra):
    candidates=np.vstack([full,*extra])
    if not len(candidates):return candidates
    keep=np.asarray(cv2.dnn.NMSBoxes(xywh(candidates[:,:4]).tolist(),candidates[:,4].tolist(),.099999,.50)).reshape(-1)
    return candidates[keep]

def run_tiles(detector,pixels,full):
    height,width=pixels.shape[:2];tw,th=round(.6*width),round(.6*height)
    crops=[];regions=[]
    for y in (0,height-th):
        for x in (0,width-tw):
            items=detector.detect(pixels[y:y+th,x:x+tw])
            rows=[]
            for d in items:
                b=d.xyxy.copy()
                b[[0,2]]=np.clip(b[[0,2]],0,tw);b[[1,3]]=np.clip(b[[1,3]],0,th)
                if np.any(b[2:]<=b[:2]):continue
                b+=np.array([x,y,x,y]);rows.append([*b,d.score])
            crops.append(np.asarray(rows,dtype=float).reshape(-1,5));regions.append([x,y,x+tw,y+th])
    return fuse(full,crops),crops,regions

def offline_data(scene,frames,gt,outputs):
    raw={k:[] for k in ('gt_ids','gt_dets','gt_classes','gt_extras','gt_crowd_ignore_regions',
        'tracker_ids','tracker_dets','tracker_classes','tracker_confidences','similarity_scores')}
    raw.update(seq=scene,num_timesteps=len(frames))
    for frame,boxes in zip(frames,outputs,strict=True):
        g=gt[gt[:,0]==frame]
        raw['gt_ids'].append(g[:,1].astype(int));raw['gt_dets'].append(g[:,2:6].copy())
        raw['gt_classes'].append(g[:,7].astype(int));raw['gt_extras'].append({'zero_marked':g[:,6].astype(int)})
        raw['gt_crowd_ignore_regions'].append(np.empty((0,4)))
        raw['tracker_ids'].append(np.arange(1,len(boxes)+1));raw['tracker_classes'].append(np.ones(len(boxes),dtype=int))
        raw['tracker_dets'].append(xywh(boxes[:,:4]));raw['tracker_confidences'].append(boxes[:,4].copy())
        raw['similarity_scores'].append(iou(xyxy(g[:,2:6]),boxes[:,:4]))
    return raw

def count_matches(data,frames,method,benchmark,scene):
    rows=[]
    for index,frame in enumerate(frames):
        similarity=data['similarity_scores'][index]
        allowed=similarity>=.5-np.finfo(float).eps
        reward=np.where(allowed,min(similarity.shape)+1+similarity,0.)
        if reward.size:
            a,b=linear_sum_assignment(reward,maximize=True);tp=int(allowed[a,b].sum())
        else:tp=0
        ng=len(data['gt_ids'][index]);nd=len(data['tracker_ids'][index])
        rows.append(dict(benchmark=benchmark,sequence=scene,original_frame=frame,method=method,GT=ng,detections_after_preproc=nd,
            TP=tp,FP=nd-tp,FN=ng-tp,GT_with_any_iou05_support=int(allowed.any(axis=1).sum())))
    return rows

def main():
    cv2.setNumThreads(2);m.verify_frozen_sources();OUT.mkdir(parents=True,exist_ok=True)
    inputs=m.datasets();model=m.PROJECT/'models/object_detection_yolox_2022nov.onnx'
    samples={i['name']:[round(i['frames']*k/4) for k in (1,2,3)] for _,_,infos in inputs for i in infos}
    plan=dict(scope='Detector-only exploratory pilot, 3 uniformly spaced frames per scene, all 11 scenes; no tracking/IDF1/HOTA claim.',
        samples=samples,methods=METHODS,score_floor=.10,input=[640,640],tile_fraction=.60,
        tiles='Four crops: top-left, top-right, bottom-left, bottom-right. 60% original width/height; approximately 1/3 adjacent overlap. Same pretrained model on each crop.',
        fusion='Full-frame detections plus tile detections clipped to each crop, mapped back to original coordinates, global IoU NMS .50; score .10.',
        evaluation='Same MOT pedestrian/distractor preprocessing; framewise maximum-cardinality one-to-one IoU>=.5 then summed-IoU assignment. TP/FP/FN and recall/precision, not mAP or tracking metrics.',
        controls='Fresh full-frame detections must exactly equal frozen original cache on every sampled frame. GT only for offline evaluation; no ROI/parameter tuning using GT.',
        provenance='Slicing-inspired implementation, not a novel detector or numerical reproduction of SAHI. AI-assisted code; no retraining.',
        references=['https://arxiv.org/abs/2202.06934','https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox'],
        sources={str(p):m.study.sha256(p) for p in (Path(__file__),model,m.PROJECT/'demo.py')})
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(plan))
    else:m.study.save_json(path,plan)
    # Fusion must preserve duplicate-free full detections when no tiles are added.
    test=np.array([[0.,0.,20.,40.,.9],[100.,0.,120.,40.,.8]])
    assert np.array_equal(fuse(test,[]),test)
    detector=YoloXDetector(model);rows=[];latencies=[];controls={}
    for benchmark,root,infos in inputs:
        cls,_=m.study.evaluator_modules(m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/'gt'),TRACKERS_FOLDER=str(ROOT/'threshold_sweep/results'/benchmark/'trackers'),
            TRACKERS_TO_EVAL=['fixed010'],BENCHMARK=benchmark,SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,
            PRINT_CONFIG=False,SEQ_INFO={i['name']:i['frames'] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info['name'];frames=samples[scene]
            cache=root/'cache'/(scene+'.npz');metadata=json.loads(cache.with_suffix('.json').read_text())
            assert m.study.sha256(cache)==metadata['cache_sha256']
            with np.load(cache) as d:old,offsets=d['boxes'],d['offsets']
            outputs=defaultdict(list);store={}
            for frame in frames:
                image=Path(info['image_dir'])/f"{frame:06}{info['extension']}"
                pixels=cv2.imread(str(image));assert pixels is not None
                start=time.perf_counter();items=detector.detect(pixels);fulltime=time.perf_counter()-start
                full=np.asarray([[*d.xyxy,d.score] for d in items],dtype=float).reshape(-1,5)
                assert np.array_equal(full,old[offsets[frame-1]:offsets[frame]]),(scene,frame,'fresh baseline drift')
                controls[f'{scene}/{frame}']=True
                start=time.perf_counter();tiled,crops,regions=run_tiles(detector,pixels,full);extra=time.perf_counter()-start
                outputs['full_frame'].append(full);outputs['full_plus_4_tiles'].append(tiled)
                store[f'frame_{frame}_full']=full;store[f'frame_{frame}_tiled']=tiled
                latencies.append(dict(benchmark=benchmark,sequence=scene,frame=frame,full_seconds=fulltime,total_tiled_seconds=fulltime+extra,
                    full_forward_passes=1,tiled_forward_passes=5,full_boxes=len(full),fused_boxes=len(tiled)))
                print(scene,frame,'full boxes',len(full),'tiled boxes',len(tiled),flush=True)
            target=OUT/'detections'/(scene+'.npz');target.parent.mkdir(exist_ok=True)
            np.savez_compressed(target,**store)
            gt=np.loadtxt(root/'gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
            gt_order=None
            for method in METHODS:
                data=dataset.get_preprocessed_seq_data(offline_data(scene,frames,gt,outputs[method]),'pedestrian')
                ids=[tuple(x) for x in data['original_gt_ids']]
                if gt_order is None:gt_order=ids
                else:assert ids==gt_order
                rows.extend(count_matches(data,frames,method,benchmark,scene))
            c.write(OUT/'frame_metrics.csv',rows);c.write(OUT/'timing.csv',latencies)
    assert len(rows)==66 and len(controls)==33
    combined=[]
    for benchmark in ('MOT17','MOT20'):
        for method in METHODS:
            selected=[r for r in rows if r['benchmark']==benchmark and r['method']==method]
            v={k:sum(r[k] for r in selected) for k in ('GT','detections_after_preproc','TP','FP','FN','GT_with_any_iou05_support')}
            combined.append(dict(benchmark=benchmark,method=method,frames=len(selected),**v,
                detection_recall_pct=100*v['TP']/v['GT'],detection_precision_pct=100*v['TP']/v['detections_after_preproc']))
    c.write(OUT/'combined_metrics.csv',combined)
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json',dict(all_33_fresh_full_frame_detections_exact=controls,
        GT_never_used_for_inference=True,same_model_score_and_preprocessing=True,all_GT_orders_match=True,frame_metric_rows=66,
        detector_only_no_tracking_claim=True,original_sources_unchanged=True))
    for r in combined:print(r,flush=True)

if __name__=='__main__':main()

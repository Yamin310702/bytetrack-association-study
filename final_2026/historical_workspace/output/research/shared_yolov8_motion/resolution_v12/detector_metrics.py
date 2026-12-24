"""Explicitly custom MOT-preprocessed person AP,not official COCO evaluator."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from box_metrics import iou
from native_metrics import LAYOUT,OUT,ROOT,dataset,write,save

THRESHOLDS=np.linspace(.5,.95,10)
def confidence_flags(overlap,scores):
    nt=len(THRESHOLDS);ng,nd=overlap.shape;flags=np.zeros((nt,nd),bool)
    if not ng or not nd:return flags
    used=np.zeros((nt,ng),bool);order=np.argsort(np.negative(scores,out=np.empty_like(scores)),kind='stable');levels=np.arange(nt)
    for j in order:
        available=np.where(used,-1.,overlap[:,j][None,:]);best=available.argmax(1);good=available[levels,best]>=THRESHOLDS
        flags[levels[good],j]=True;used[levels[good],best[good]]=True
    return flags

def ap_from_flags(flags,scores,total):
    if not len(scores) or not total:return [0.]*len(THRESHOLDS)
    order=np.argsort(np.negative(scores,out=np.empty_like(scores)),kind='stable');result=[]
    for row in flags:
        r=row[order];tp=np.cumsum(r,dtype=float);fp=np.cumsum(np.logical_not(r),dtype=float)
        den=np.add(tp,fp,out=np.empty_like(tp));precision=np.divide(tp,den,out=np.zeros_like(tp),where=den>0);recall=np.divide(tp,total,out=np.empty_like(tp))
        reverse=np.empty_like(precision);np.maximum.accumulate(precision[::-1],out=reverse);envelope=reverse[::-1]
        positions=np.searchsorted(recall,np.linspace(0,1,101),side='left');values=np.zeros(101);ok=positions<len(envelope);values[ok]=envelope[positions[ok]];result.append(float(values.mean()))
    return result

def coverage_pairs(overlap):
    nr,nc=overlap.shape
    if not nr or not nc:return []
    allowed=overlap>=.5;cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-(min(nr,nc)+1+overlap),0.)
    a,b=linear_sum_assignment(cost);return [(i,j) for i,j in zip(a,b) if j<nc and allowed[i,j]]

def evaluate_detectors(phase,jobs,cls):
    root=OUT/'tracking'/phase;split=LAYOUT['splits'][phase];rows=[];coverage=[];availability={}
    for seed,size in jobs:
        identity=f's{seed}_r{size}';scores=[];flags=[];ngt=0;tp=0;ndet=0;high_tp=0
        apds=dataset(cls,root/'detection_eval/ap/MOT17/trackers',split,[identity]);trackds=dataset(cls,root/'detection_eval/track_floor/MOT17/trackers',split,[identity])
        for scene in split:
            ap=apds.get_preprocessed_seq_data(apds.get_raw_seq_data(identity,scene),'pedestrian')
            track=trackds.get_preprocessed_seq_data(trackds.get_raw_seq_data(identity,scene),'pedestrian')
            z=np.load(root/'detections'/identity/f'{scene}.npz');raw=z['boxes'];offset=z['offsets']
            for f in range(split[scene]['validation_frames']):
                # Native box fields are xywh. Compare raw native IoUs to safe math.
                ov=iou(ap['gt_dets'][f],ap['tracker_dets'][f],xywh=True)
                np.testing.assert_allclose(ov,ap['similarity_scores'][f],rtol=1e-12,atol=1e-12)
                conf=ap['tracker_confidences'][f];flags.append(confidence_flags(ov,conf));scores.append(conf);ngt+=len(ap['gt_ids'][f])
                ov2=iou(track['gt_dets'][f],track['tracker_dets'][f],xywh=True);pairs=coverage_pairs(ov2);tp+=len(pairs);ndet+=len(track['tracker_ids'][f])
                high=track['tracker_confidences'][f]>=.6;high_tp+=len(coverage_pairs(ov2[:,high]))
                gtxy=track['gt_dets'][f].copy();gtxy[:,2:]+=gtxy[:,:2];raw_boxes=raw[offset[f]:offset[f+1],:4];rawov=iou(gtxy,raw_boxes)
                for i,g in enumerate(track['original_gt_ids'][f]):
                    row=dict(seed=seed,size=size,scene=scene,frame=f+1,gt_id=int(g),raw_candidate=bool((rawov[i]>=.5).any()),evaluated_candidate=bool((ov2[i]>=.5).any()),gt_height=float(track['gt_dets'][f][i,3]))
                    coverage.append(row);availability[(seed,size,scene,f+1,int(g))]=row
        s=np.concatenate(scores);a=ap_from_flags(np.concatenate(flags,axis=1),s,ngt)
        rows.append(dict(seed=seed,size=size,custom_AP50=100*a[0],custom_AP50_95=100*float(np.mean(a)),one_to_one_recall=100*tp/max(ngt,1),one_to_one_precision=100*tp/max(ndet,1),
            high_score_recall=100*high_tp/max(ngt,1),GT=ngt,TP=tp,FP=ndet-tp,FN=ngt-tp,AP_detections=len(s),tracking_detections=ndet))
        print(phase,identity,'AP50',round(100*a[0],3),'recall',round(100*tp/ngt,3),flush=True)
    write(root/'detector_metrics.csv',rows);write(root/'detection_coverage.csv',coverage)
    return rows,availability

def decompose_FN(phase,methods,matches,availability):
    root=OUT/'tracking'/phase;split=LAYOUT['splits'][phase];rows=[]
    for method in methods:
        parts=method.split('_');seed=int(parts[0][1:]);size=int(parts[1][1:]);matched={(r['sequence'],r['frame'],r['gt_id']) for r in matches if r['variant']==method}
        for scene in split:
            a=[v for k,v in availability.items() if k[0]==seed and k[1]==size and k[2]==scene and (scene,v['frame'],v['gt_id']) not in matched]
            rows.append(dict(variant=method,seed=seed,size=size,scene=scene,FN=len(a),no_raw_box=sum(not r['raw_candidate'] for r in a),raw_box_present=sum(r['raw_candidate'] for r in a),
                no_evaluated_box=sum(not r['evaluated_candidate'] for r in a),evaluated_box_present=sum(r['evaluated_candidate'] for r in a),small_height_FN=sum(r['gt_height']<64 for r in a)))
    write(root/'FN_decomposition.csv',rows)
    return rows

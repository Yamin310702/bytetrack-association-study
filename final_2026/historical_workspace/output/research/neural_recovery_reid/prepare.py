"""Same original labels/base history, two feature pipelines on the same full crops."""
import csv,json
from collections import defaultdict,deque
from pathlib import Path
import cv2
import numpy as np
import reid_runtime as e
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';c=e.c

def main():
 cv2.setNumThreads(2);split=json.loads((c.ARCHIVE/'split_info.json').read_text());metadata=list(csv.DictReader((ROOT/'neural_recovery_study/results/pair_label_audit.csv').open()));allchecks={}
 for descriptor in ['reid','hsv_full']:
  bykey=defaultdict(deque)
  for q in metadata:bykey[q['sequence'],int(q['frame']),int(q['track_id']),float(q['IoU']),float(q['score'])].append(q)
  bases=[];histories=[];lengths=[];labels=[];scenes=[];valid=0
  for scene,info in split.items():
   data=e.load_features(scene);boxes,offsets,_=data;mod,t=e.create_base(scene,info['fps'],data,descriptor);rows=[]
   def collect(tracks,dets,pred,min_iou,min_scores):
    nonlocal valid
    pairs,b,h,ll,ov=e.pair_features(tracks,dets,pred,t.frame,info['fps'],descriptor)
    for k,(i,j) in enumerate(pairs):
     q=bykey[scene,t.frame,tracks[i].id,float(ov[i,j]),dets[j].score].popleft()
     if int(q['label'])>=0:bases.append(b[k]);histories.append(h[k]);lengths.append(ll[k]);labels.append(int(q['label']));scenes.append(scene);valid+=int(b[k,-1]>0)
    return []
   mod.recovery_assign=collect
   for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    for q in t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]]):
     x,y,xx,yy=q.detection.xyxy;rows.append([frame,q.track_id,x,y,xx-x,yy-y,q.detection.score,-1,-1,-1])
   old=np.loadtxt(ROOT/'neural_recovery_study/results/MOT17/trackers/none/data'/(scene+'.txt'),delimiter=',',ndmin=2);assert np.array_equal(np.asarray(rows),old);allchecks[descriptor+'/'+scene]=True
   print(descriptor,scene,'template collection replay exact',flush=True)
  assert all(not v for v in bykey.values()) and len(labels)==517
  with np.load(ROOT/'neural_recovery_study/results/training_pairs.npz') as old:assert np.array_equal(np.stack(bases)[:,:15],old['base']) and np.array_equal(np.stack(histories),old['history']) and np.array_equal(np.asarray(labels),old['labels']) and np.array_equal(np.asarray(scenes),old['scenes'])
  np.savez_compressed(OUT/('training_pairs_'+descriptor+'.npz'),base=np.stack(bases),history=np.stack(histories),lengths=np.asarray(lengths,dtype=np.int64),labels=np.asarray(labels,dtype=np.int64),scenes=np.asarray(scenes));print(descriptor,'usable',len(labels),'valid appearance',valid,flush=True)
 c.m.study.save_json(OUT/'data_checks.json',dict(all_14_collection_controls_exact=allchecks,all517_labels_original_features_and_histories_identical=True,GT_only_offline_labels=True,pipelines=['reid_full_box','hsv_full_box'],no_GT_crops=True));c.m.verify_frozen_sources()
if __name__=='__main__':main()

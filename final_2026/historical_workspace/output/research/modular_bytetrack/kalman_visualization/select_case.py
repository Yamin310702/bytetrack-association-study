"""Choose a natural missing-observation episode for an educational trace, not model tuning."""
import json,sys,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results';Y8=PROJECT/'yolov8n_study/results'
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as context
c=context.c

def main():
 OUT.mkdir(exist_ok=True);split=json.loads((c.ARCHIVE/'split_info.json').read_text());cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(Y8/'MOT17/trackers'),TRACKERS_TO_EVAL=['D_two_stage'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg);candidates=[]
 for scene,info in split.items():
  data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data('D_two_stage',scene),'pedestrian');hits=[];metrics[0].observe_match=lambda f,t,g,ov,sw:hits.append((int(f),int(t),int(g),float(ov),bool(sw)));metrics[0].eval_sequence(data);matches={(f,t):(g,sw) for f,t,g,ov,sw in hits}
  gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)];truth={(int(q[0]),int(q[1])):q for q in gt};trackrows=np.loadtxt(Y8/'MOT17/trackers/D_two_stage/data'/(scene+'.txt'),delimiter=',',ndmin=2)
  with np.load(Y8/'cache'/(scene+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
  for tid in np.unique(trackrows[:,1]).astype(int):
   rows=trackrows[trackrows[:,1]==tid]
   for i in range(4,len(rows)-3):
    before,after=int(rows[i,0]),int(rows[i+1,0]);gap=after-before-1
    if not 1<=gap<=3:continue
    h=matches.get((before,tid));post=matches.get((after,tid))
    if not h or not post or h[0]!=post[0] or post[1]:continue
    gid=h[0];history=rows[max(0,i-4):i+1];window_start=max(1,before-3);window_end=min(info['validation_frames'],after+3)
    if not all((f,gid) in truth for f in range(window_start,window_end+1)):continue
    if any(matches.get((int(q[0]),tid),(None,))[0]!=gid for q in history):continue
    if any(truth[f,gid][8]<.3 for f in range(window_start,window_end+1)):continue
    supported=[]
    for f in range(before+1,after):
     q=truth[f,gid];box=np.array([[q[2],q[3],q[2]+q[4],q[3]+q[5]]]);dets=boxes[offsets[f-1]:offsets[f]];ov=c.m.original.iou_matrix(box,dets[:,:4]) if len(dets) else np.zeros((1,0));supported.append(bool((ov>=.5).any()))
    candidates.append(dict(sequence=scene,track_id=int(tid),gt_id=int(gid),last_observation_frame=before,return_frame=after,missed_frames=gap,window_start=window_start,window_end=window_end,gap_frames_with_any_detection_support=sum(supported),gap_frames_without_detection_support=gap-sum(supported),all_window_GT_visibility_ge_030=True))
 # Predefined educational preference: larger visible crops scene05, then a two-frame gap with missing detections.
 # No selection based on prediction error or whether Kalman beats a no-motion baseline.
 candidates.sort(key=lambda q:(q['sequence']!='MOT17-05-FRCNN',q['missed_frames']!=2,q['gap_frames_without_detection_support']==0,q['window_start'],q['track_id']))
 assert candidates,'No natural episode satisfies selection protocol'
 chosen=candidates[0];chosen.update(selection='Post-hoc pedagogic case. Prefer scene05,2-frame gap,at least one absent-support frame,then earliest window. NOT selected by Kalman prediction accuracy. Not general performance validation.',candidate_count=len(candidates),date='2026-11-28')
 (OUT/'case.json').write_text(json.dumps(chosen,indent=2));(OUT/'all_candidate_episodes.json').write_text(json.dumps(candidates,indent=2));print(json.dumps(chosen,indent=2))
if __name__=='__main__':main()

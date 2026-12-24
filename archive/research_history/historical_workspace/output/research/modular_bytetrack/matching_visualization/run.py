"""Actual high-stage IoU matrix and assignment for the existing Kalman teaching frame.
Read-only replay logging; compare Greedy/Hungarian on exactly the same captured state.
"""
import csv,hashlib,inspect,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results';Y8=PROJECT/'yolov8n_study/results';sys.path.insert(0,str(PROJECT))
import modular_tracker as mt
from assignment import iou_matrix
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as context
c=context.c

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
 if rows:c.c.write(OUT/name,rows)
 else:(OUT/name).write_text('')
def main():
 OUT.mkdir(exist_ok=True);case=json.loads((PROJECT/'kalman_visualization/results/case.json').read_text());scene=case['sequence'];target=case['track_id'];frame=case['return_frame'];split=json.loads((c.ARCHIVE/'split_info.json').read_text());info=split[scene]
 with np.load(Y8/'cache'/(scene+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
 manifest=json.loads((Y8/'plan.json').read_text())['source_sha256']
 for name in ['kalman.py','assignment.py','modular_tracker.py']:assert sha(PROJECT/name)==manifest[str(PROJECT/name)]
 original=mt.match_overlaps;clock={'frame':0};calls=[];original_boxes=boxes.copy()
 def logged(overlap,minimum,method):
  selected=original(overlap,minimum,method)
  if clock['frame']==frame:
   scope=inspect.currentframe().f_back.f_locals;pool=scope['pool'];indices=scope['indices'];d=scope['d'];predictions=scope['predictions'];greedy=original(overlap.copy(),minimum,'greedy');hungarian=original(overlap.copy(),minimum,'hungarian');assert selected==hungarian
   calls.append(dict(stage=scope['name'],minimum=float(minimum),tracks=[dict(track_id=t.id,last_seen=t.last_seen,state=t.state,prediction_box=predictions[t.id].copy().tolist()) for t in pool],detections=[dict(det_index=int(k),display_id='D'+str(k+1),box=d[k,:4].copy().tolist(),score=float(d[k,4])) for k in indices],IoU=overlap.copy().tolist(),greedy=[list(p) for p in greedy],hungarian=[list(p) for p in hungarian],selected=[list(p) for p in selected]))
  return selected
 mt.match_overlaps=logged
 try:
  tracker=mt.Tracker(mt.Config(max_missed=info['fps']));rows=[]
  for f,(aa,zz) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   clock['frame']=f
   for q in tracker.update(boxes[aa:zz]):
    ff,tid,left,top,right,bottom,score=q;rows.append([ff,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
 finally:mt.match_overlaps=original
 path=OUT/'instrumented_prediction.txt'
 with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
 assert path.read_bytes()==(Y8/'MOT17/trackers/D_two_stage/data'/(scene+'.txt')).read_bytes();assert np.array_equal(boxes,original_boxes)
 high=next(q for q in calls if q['stage']=='high');matrix=np.array(high['IoU']);assert target in [t['track_id'] for t in high['tracks']];target_row=next(i for i,t in enumerate(high['tracks']) if t['track_id']==target);pair=next((i,j) for i,j in high['selected'] if i==target_row);target_col=pair[1]
 # Offline GT ownership and current output matches from the audited CLEAR evaluator.
 cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(Y8/'MOT17/trackers'),TRACKERS_TO_EVAL=['D_two_stage'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={scene:info['validation_frames']});ds=cls(cfg);data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data('D_two_stage',scene),'pedestrian');hits=[];metrics[0].observe_match=lambda f,t,g,ov,sw:hits.append((int(f),int(t),int(g),float(ov),bool(sw)));result=metrics[0].eval_sequence(data);past={};current={}
 for f,t,g,ov,sw in hits:
  if f<frame:past[t]=dict(gt_id=g,last_CLEAR_match=f)
  elif f==frame:current[t]=dict(gt_id=g,box_GT_IoU=ov,IDSW=sw)
 gt=data['gt_dets'][frame-1];gtxyxy=gt.copy();np.add(gt[:,0],gt[:,2],out=gtxyxy[:,2]);np.add(gt[:,1],gt[:,3],out=gtxyxy[:,3]);gids=data['original_gt_ids'][frame-1]
 for t in high['tracks']:t.update(previous_GT=past.get(t['track_id'],{}).get('gt_id',''),previous_CLEAR_frame=past.get(t['track_id'],{}).get('last_CLEAR_match',''),current_CLEAR_GT=current.get(t['track_id'],{}).get('gt_id',''),current_IDSW=current.get(t['track_id'],{}).get('IDSW',False))
 for d in high['detections']:
  ov=iou_matrix(np.array(d['box'])[None],gtxyxy)[0];d['supported_GT_ids']=[int(gids[i]) for i in np.flatnonzero(ov>=.5)]
 # Connected eligible candidate graph around T39, used for a readable zoom only.
 allowed=matrix>=high['minimum'];rr={target_row};cc=set()
 while True:
  newcc={j for i in rr for j in np.flatnonzero(allowed[i])};newrr=rr|{i for j in newcc for i in np.flatnonzero(allowed[:,j])}
  if newcc==cc and newrr==rr:break
  rr,cc=newrr,newcc
 rr=sorted(map(int,rr));cc=sorted(map(int,cc));bonus=min(matrix.shape)+1;cost=np.zeros((matrix.shape[0],matrix.shape[1]+matrix.shape[0]));cost[:,:matrix.shape[1]]=np.where(allowed,-(bonus+matrix),0.)
 edges=[]
 for i,t in enumerate(high['tracks']):
  for j,d in enumerate(high['detections']):edges.append(dict(track_id=t['track_id'],previous_GT=t['previous_GT'],detection=d['display_id'],detection_index=d['det_index'],score=d['score'],IoU=float(matrix[i,j]),eligible=bool(allowed[i,j]),greedy_selected=[i,j] in high['greedy'],hungarian_selected=[i,j] in high['hungarian'],cost=float(cost[i,j]),supported_GT_ids=';'.join(map(str,d['supported_GT_ids']))))
 save('all_high_stage_pairs.csv',edges);save('tracks.csv',high['tracks']);save('detections.csv',high['detections'])
 with (OUT/'iou_matrix.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['track']+[d['display_id'] for d in high['detections']]);w.writerows([['T'+str(t['track_id'])]+matrix[i].tolist() for i,t in enumerate(high['tracks'])])
 with (OUT/'cost_matrix_with_unmatched.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['track']+[d['display_id'] for d in high['detections']]+['unmatched'+str(k+1) for k in range(matrix.shape[0])]);w.writerows([['T'+str(t['track_id'])]+cost[i].tolist() for i,t in enumerate(high['tracks'])])
 summary=dict(sequence=scene,frame=frame,original_frame=info['first_original_frame']+frame-1,target_track=target,target_detection=high['detections'][target_col]['display_id'],target_detection_index=high['detections'][target_col]['det_index'],target_IoU=float(matrix[target_row,target_col]),target_score=high['detections'][target_col]['score'],target_previous_GT=high['tracks'][target_row]['previous_GT'],target_current_GT=high['tracks'][target_row]['current_CLEAR_GT'],target_IDSW=high['tracks'][target_row]['current_IDSW'],high_stage_shape=list(matrix.shape),greedy_count=len(high['greedy']),hungarian_count=len(high['hungarian']),greedy_IoU_sum=float(sum(matrix[i,j] for i,j in high['greedy'])),hungarian_IoU_sum=float(sum(matrix[i,j] for i,j in high['hungarian'])),same_pair_set=set(map(tuple,high['greedy']))==set(map(tuple,high['hungarian'])),target_component_rows=rr,target_component_columns=cc,cost_bonus=bonus,scope='Single real-frame diagnostic with fixed D state. Greedy static comparison is not a whole-tracker rerun or independent validation.')
 assert summary['target_current_GT']==case['gt_id'] and not summary['target_IDSW'];(OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'stage_calls.json').write_text(json.dumps(calls,indent=2));(OUT/'high_stage.json').write_text(json.dumps(high,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(full_scene_instrumented_export_exact=True,input_cache_unchanged=True,all3_core_files_unchanged=True,same_matrix_for_greedy_and_hungarian=True,GT_only_offline=True,T39_current_GT47_and_no_IDSW_verified=True,full_matrix_saved=True,zoom_is_not_resolved_as_separate_assignment=True),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

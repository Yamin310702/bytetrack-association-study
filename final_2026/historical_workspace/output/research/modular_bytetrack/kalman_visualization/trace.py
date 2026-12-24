"""Read-only diagnostic instrumentation of the exact own Kalman calls.
Tracker emits raw detector boxes; posterior boxes drawn here are diagnostic, not new outputs.
"""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;OUT=HERE/'results';Y8=PROJECT/'yolov8n_study/results';sys.path.insert(0,str(PROJECT))
import modular_tracker as mt
from kalman import measurement
from assignment import iou_matrix

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 case=json.loads((OUT/'case.json').read_text());scene=case['sequence'];target=case['track_id'];first,last=case['window_start'],case['window_end'];root=PROJECT.parent;info=json.loads((root/'official_controlled_comparison_review/split_info.json').read_text())[scene];source_manifest=json.loads((Y8/'plan.json').read_text())['source_sha256']
 for name in ['kalman.py','assignment.py','modular_tracker.py']:assert sha(PROJECT/name)==source_manifest[str(PROJECT/name)]
 with np.load(Y8/'cache'/(scene+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
 original=boxes.copy();clock={'frame':0};records={};parent=mt.KalmanFilter
 def eligible(obj):return obj.diagnostic_tid==target and first<=clock['frame']<=last
 class LoggedFilter(parent):
  def __init__(self,box):super().__init__(box);self.diagnostic_tid=None
  def predict(self):
   before=self.x.copy();beforeP=self.P.copy();result=super().predict()
   if eligible(self):records[clock['frame']]=dict(frame=clock['frame'],previous_x=before.tolist(),previous_P=beforeP.tolist(),predicted_x=self.x.copy().tolist(),predicted_P=self.P.copy().tolist(),predicted_box=result.copy().tolist(),R=self.R.copy().tolist(),updated=False)
   return result
  def update(self,box):
   take=eligible(self)
   if take:
    z=measurement(box);residual=z-self.H@self.x;S=self.H@self.P@self.H.T+self.R;K=np.linalg.solve(S,self.H@self.P).T
    records[clock['frame']].update(measurement=z.tolist(),detection_box=np.asarray(box).copy().tolist(),residual=residual.tolist(),S=S.tolist(),K=K.tolist(),updated=True)
   super().update(box)
   if take:records[clock['frame']].update(updated_x=self.x.copy().tolist(),updated_P=self.P.copy().tolist(),updated_box=self.box().tolist())
 mt.KalmanFilter=LoggedFilter
 try:
  tracker=mt.Tracker(mt.Config(max_missed=info['fps']));rows=[];frame_outputs={}
  for frame,(aa,zz) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   clock['frame']=frame
   for t in tracker.tracks:t.filter.diagnostic_tid=t.id
   outputs=tracker.update(boxes[aa:zz]);frame_outputs[frame]=outputs
   for q in outputs:
    ff,tid,left,top,right,bottom,score=q;rows.append([ff,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
   if first<=frame<=last:
    t=next(t for t in tracker.tracks if t.id==target);assert frame in records,'Selected track must be initialized before window'
    rec=records[frame];rec.update(original_frame=info['first_original_frame']+frame-1,track_id=target,gt_id=case['gt_id'],state=t.state,posterior_or_prediction_x=t.filter.x.copy().tolist(),posterior_or_prediction_P=t.filter.P.copy().tolist(),last_seen=t.last_seen)
    own=[q for q in tracker.events if q['frame']==frame and q['track_id']==target]
    rec['association_stage']=own[-1]['stage'] if own else 'none';rec['det_index']=own[-1]['det_index'] if own else None;rec['detection_score']=float(boxes[aa+rec['det_index'],4]) if rec['det_index'] is not None else None
 finally:mt.KalmanFilter=parent
 path=OUT/'instrumented_prediction.txt'
 with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
 assert path.read_bytes()==(Y8/'MOT17/trackers/D_two_stage/data'/(scene+'.txt')).read_bytes();assert np.array_equal(boxes,original)
 gt=np.loadtxt(root/'detector_pipeline_swap/results/common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);truth={int(q[0]):q for q in gt if int(q[1])==case['gt_id'] and q[6]!=0 and q[7]==1};source_outputs=np.asarray(rows);previous_measurements=source_outputs[(source_outputs[:,1]==target)&(source_outputs[:,0]<first)];assert len(previous_measurements);lastbox=previous_measurements[-1,2:6].copy();lastbox[2:]+=lastbox[:2];last_measurement=measurement(lastbox);flat=[]
 for frame,rec in sorted(records.items()):
  g=truth[frame];gbox=np.array([g[2],g[3],g[2]+g[4],g[3]+g[5]]);center=measurement(gbox)[:2];pred=np.array(rec['predicted_x']);P=np.array(rec['predicted_P']);post=np.array(rec['posterior_or_prediction_x']);postP=np.array(rec['posterior_or_prediction_P']);rec.update(GT_box=gbox.tolist(),GT_center=center.tolist(),GT_visibility=float(g[8]),no_motion_center=last_measurement[:2].copy().tolist(),prediction_error=float(np.linalg.norm(pred[:2]-center)),no_motion_error=float(np.linalg.norm(last_measurement[:2]-center)),posterior_or_prediction_error=float(np.linalg.norm(post[:2]-center)))
  current=boxes[offsets[frame-1]:offsets[frame]];ov=iou_matrix(gbox[None],current[:,:4])[0];supported=np.flatnonzero(ov>=.5);rec['available_GT_support_count']=len(supported)
  if len(supported):
   j=int(supported[np.argmax(ov[supported])]);rec.update(best_available_detection_local_index=j,best_available_detection_assigned_tracks=[e['track_id'] for e in tracker.events if e['frame']==frame and e['det_index']==j],best_available_detection_box=current[j,:4].tolist(),best_available_detection_score=float(current[j,4]),best_available_detection_GT_IoU=float(ov[j]),best_available_detection_prediction_IoU=float(iou_matrix(np.array(rec['predicted_box'])[None],current[j:j+1,:4])[0,0]))
  assert np.linalg.eigvalsh(P).min()>-1e-8 and np.linalg.eigvalsh(postP).min()>-1e-8
  if rec['updated']:
   K=np.array(rec['K']);res=np.array(rec['residual']);assert np.allclose(post,pred+K@res,atol=1e-10);assert np.linalg.eigvalsh(P-postP).min()>-1e-8;assert rec['detection_score'] is not None;last_measurement=np.array(rec['measurement'])
  else:assert np.array_equal(pred,post) and np.array_equal(P,postP) and rec['association_stage']=='none'
  flat.append(dict(frame=frame,original_frame=rec['original_frame'],track_id=target,GT=case['gt_id'],stage=rec['association_stage'],updated=rec['updated'],score=rec['detection_score'],predicted_cx=pred[0],predicted_cy=pred[1],measurement_cx=rec.get('measurement',['',''])[0],measurement_cy=rec.get('measurement',['',''])[1],posterior_cx=post[0],posterior_cy=post[1],predicted_sigma_x=np.sqrt(P[0,0]),posterior_sigma_x=np.sqrt(postP[0,0]),prediction_error=rec['prediction_error'],no_motion_error=rec['no_motion_error'],posterior_error=rec['posterior_or_prediction_error'],available_GT_support=len(supported)))
 trace=list(records.values());assert len(trace)<=10;missing=[q for q in trace if case['last_observation_frame']<q['frame']<case['return_frame']];assert len(missing)==case['missed_frames'] and all(not q['updated'] for q in missing);return_row=records[case['return_frame']];assert return_row['updated'] and return_row['association_stage']=='high'
 (OUT/'trace.json').write_text(json.dumps(trace,indent=2))
 with (OUT/'trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 summary=dict(sequence=scene,track_id=target,GT=case['gt_id'],window_frames=len(trace),missed_frames=[q['frame'] for q in missing],mean_gap_prediction_error=float(np.mean([q['prediction_error'] for q in missing])),mean_gap_no_motion_error=float(np.mean([q['no_motion_error'] for q in missing])),sigma_before_gap=float(np.sqrt(np.array(records[case['last_observation_frame']]['posterior_or_prediction_P'])[0,0])),sigma_last_gap=float(np.sqrt(np.array(missing[-1]['predicted_P'])[0,0])),return_predicted_sigma=float(np.sqrt(np.array(return_row['predicted_P'])[0,0])),return_updated_sigma=float(np.sqrt(np.array(return_row['updated_P'])[0,0])),updated_boxes_are_diagnostic_only=True)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(instrumented_whole_scene_export_exact=True,input_cache_unchanged=True,all3_core_sources_unchanged=True,predict_only_states_and_covariance_unchanged_without_measurement=True,all_update_equations_verified=True,all_covariances_PSD=True,update_covariance_contraction_verified=True,missing_and_high_return_frames_verified=True,GT_only_posthoc=True,case_not_selected_by_prediction_error=True),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

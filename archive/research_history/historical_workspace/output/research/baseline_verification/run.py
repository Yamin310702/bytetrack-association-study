"""Frozen-input custom replay and descriptive audit against archived ByteTrack.

Does not rerun the official tracker or claim algorithm equivalence.
"""
import csv,hashlib,importlib.util,io,json,sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
PROJECT=ROOT/'custom_opencv_tracker';SWAP=ROOT/'detector_pipeline_swap/results';ARCH=ROOT/'official_controlled_comparison_review'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2))
def csvsave(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
spec=importlib.util.spec_from_file_location('baseline_verification_core',PROJECT/'tracker.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)

def tests():
 b=np.array([78.,0.,118.,100.]);D=lambda score:core.Detection(b.copy(),score)
 t=core.Tracker('fixed-010',buffer=30)
 assert t.update([D(.9)])==[]
 assert t.update([D(.9)])[0].track_id==1
 assert t.update([D(.10)])[0].track_id==1
 assert not t.update([])
 assert not t.update([D(.2)]) and len(t.tracks)==1
 assert t.update([D(.9)])[0].track_id==1
 fresh=core.Tracker()
 for _ in range(5):assert not fresh.update([D(.2)])
 k=core.Track(1,D(.9),1)
 k.filter.statePost=np.array([98.,50.,40.,100.,2.,0.,0.,0.]).reshape(8,1)
 k.predict();assert np.isclose(k.filter.statePre[0,0],100)
 assert np.allclose(np.diag(k.filter.processNoiseCov),[25.]*4+[.390625]*4)
 assert np.allclose(k.filter.measurementNoiseCov,np.eye(4)*25)
 assert np.allclose(k.filter.errorCovPre,k.filter.errorCovPre.T)
 assert np.linalg.eigvalsh(k.filter.errorCovPre).min()>0
 k.filter.errorCovPre=np.eye(8)*75
 k.filter.correct(np.array([113.,50.,40.,100.]).reshape(4,1))
 assert np.isclose(k.filter.statePost[0,0],109.75)
 assert np.isclose(k.filter.errorCovPost[0,0],18.75)
 assert np.isclose(core.iou_matrix(np.array([[0.,0.,10.,10.]]),np.array([[5.,0.,15.,10.]]))[0,0],1/3)
 original=core.iou_matrix
 try:
  core.iou_matrix=lambda a,b:np.array([[.9,.6],[.6,.49]])
  pairs=core.assign([SimpleNamespace(id=1),SimpleNamespace(id=2)],[D(.2),D(.2)],{1:b,2:b},.5,[.1,.1])
  assert set(pairs)=={(0,1),(1,0)}
 finally:core.iou_matrix=original
 return dict(first_birth_tentative=True,next_high_confirms=True,low_boundary_inclusive=True,
  lost_low_refused_but_retained=True,high_reconnects_same_ID=True,low_boxes_cannot_birth=True,
  numerical_prediction_and_Q_R=True,prediction_covariance_symmetric_positive=True,
  numerical_Kalman_correction=True,iou_geometry=True,assignment_maximizes_cardinality_first=True)

def main():
 cv2.setNumThreads(2);OUT.mkdir(parents=True,exist_ok=True)
 split=json.loads((ARCH/'split_info.json').read_text());env=json.loads((ARCH/'environment.json').read_text())
 files=[Path(__file__),PROJECT/'tracker.py',ARCH/'high_only_source.py',ARCH/'ablation_only.patch',ARCH/'environment.json',SWAP/'combined_comparison.csv']
 before={str(p):sha(p) for p in files}
 plan=dict(purpose='Verify frozen custom baseline and locate output differences before changing algorithms.',
  scope='Seven inspected MOT17 half-val windows, 2652 frames. Official outputs are archived, not a fresh official replay.',
  identity_warning='Track numbers are arbitrary. Spatial pairing of exported boxes is descriptive and is not an internal association trace or GT identity accuracy.',
  comparison='Original custom fixed .10 baseline versus archived official reference. No refined custom variants used for primary replay.',
  spatial_pairing='Maximum-cardinality then summed-IoU assignment at output IoU >= .50. Official corrected boxes differ from raw custom detections.',
  official_revision=env['byte_revision'],sources=before)
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 checks=tests();frames=[];summaries=[];provenance={}
 for scene,info in split.items():
  cache=SWAP/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
  old=SWAP/'MOT17/trackers/mot_ablation_pipeline/data'/(scene+'.txt')
  official=SWAP/'MOT17/trackers/official_reference/data'/(scene+'.txt')
  archive=ARCH/'trackers/full_bytetrack/data'/(scene+'.txt')
  meta=json.loads(old.with_suffix('.json').read_text())
  assert sha(old)==meta['prediction_sha256'] and sha(cache)==meta['cache_sha256']
  assert official.read_bytes()==archive.read_bytes()
  with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
  assert len(offsets)==info['validation_frames']+1
  tracker=core.Tracker('fixed-010',buffer=info['fps']);rows=[]
  for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   observations=tracker.update([core.Detection(x[:4].copy(),float(x[4])) for x in boxes[a:b]])
   assert len({o.track_id for o in observations})==len(observations)
   assert len({id(o.detection) for o in observations})==len(observations)
   for o in observations:
    x,y,r,bottom=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
  stream=io.StringIO(newline='');csv.writer(stream).writerows(rows)
  assert stream.getvalue().encode()==old.read_bytes(),scene
  a=np.asarray(rows);b=np.loadtxt(official,delimiter=',',ndmin=2)
  counts=0;first=None;totalpairs=0
  for frame in range(1,info['validation_frames']+1):
   aa=a[a[:,0]==frame];bb=b[b[:,0]==frame]
   na,nb=len(aa),len(bb);matched=0
   if na and nb:
    ab=aa[:,2:6].copy();ab[:,2:]+=ab[:,:2]
    bc=bb[:,2:6].copy();bc[:,2:]+=bc[:,:2]
    overlap=core.iou_matrix(ab,bc);valid=overlap>=.5
    reward=np.where(valid,min(na,nb)+1+overlap,0)
    rr,cc=linear_sum_assignment(reward,maximize=True);matched=int(valid[rr,cc].sum())
   differs=matched!=na or matched!=nb
   counts+=differs;totalpairs+=matched
   if differs and first is None:first=frame
   frames.append(dict(sequence=scene,local_frame=frame,original_frame=info['first_original_frame']+frame-1,
    custom_outputs=na,official_outputs=nb,spatial_pairs_iou05=matched,custom_spatially_unpaired=na-matched,
    official_spatially_unpaired=nb-matched,spatial_output_difference=differs))
  summaries.append(dict(sequence=scene,frames=info['validation_frames'],custom_outputs=len(a),official_outputs=len(b),
   first_spatial_difference_local_frame=first,first_spatial_difference_original_frame=info['first_original_frame']+first-1 if first else None,
   frames_with_spatial_difference=counts,spatial_pairs_iou05=totalpairs,custom_replay_exact=True,official_archive_exact=True))
  provenance[scene]=dict(cache_sha256=sha(cache),custom_prediction_sha256=sha(old),official_prediction_sha256=sha(official))
  print(scene,'custom replay exact; archived outputs compared',flush=True)
 assert sum(r['frames'] for r in summaries)==2652
 csvsave(OUT/'frame_output_comparison.csv',frames);csvsave(OUT/'sequence_summary.csv',summaries)
 differences=[
  ('Kalman state','cx,cy,w,h and velocities','cx,cy,a,h and velocities','Different motion/shape model'),
  ('High score boundary','score >= .60','score > track_thresh (.60 here)','Boundary behavior differs'),
  ('Low score boundary','score >= .10 and < .60','score > .10 and < track_thresh','Boundary behavior differs'),
  ('Birth threshold','.60','.70 when track_thresh=.60','Different initialization opportunities'),
  ('First-frame birth','Tentative, no output until next high match','activate() immediately activates frame-1 tracks','Expected initial output difference'),
  ('First matching pool','All retained tracks including tentative','Confirmed tracked + lost; unconfirmed handled later','Different competition/order'),
  ('High association','IoU >= .30; cardinality then IoU','Score fusion enabled; match_thresh=.90','Different objective and eligibility'),
  ('Output geometry','Raw matched detector box','Kalman-corrected STrack.tlwh','Equal detector input need not yield equal boxes'),
  ('Duplicate tracks','No explicit pairwise duplicate-removal stage','remove_duplicate_stracks()','Different retained/output histories'),
  ('Retention','Source FPS is supplied as buffer directly','int(frame_rate/30 * track_buffer) in source','Archived constructor frame_rate must be checked before equating durations')]
 csvsave(OUT/'implementation_differences.csv',[dict(component=a,custom=b,official_archived_source=c,meaning=d) for a,b,c,d in differences])
 metrics=list(csv.DictReader((SWAP/'combined_comparison.csv').open()))
 chosen=[r for r in metrics if r['variant'] in ('mot_ablation_pipeline','official_reference')]
 csvsave(OUT/'audited_baseline_metrics.csv',chosen)
 assert before=={str(p):sha(p) for p in files}
 save(OUT/'checks.json',dict(controls=checks,all_seven_custom_replays_exact=True,all_seven_official_archive_copies_exact=True,
  frames=2652,original_sources_unchanged=True,official_fresh_replay=False,algorithm_equivalence=False,provenance=provenance))
 report='BASELINE VERIFICATION — STAGE 1\n\n'
 report+='PASS: all seven custom baselines reproduce saved predictions byte-for-byte (2,652 frames).\n'
 report+='PASS: 11 numerical/behavioral control groups, including Kalman covariance, correction, lifecycle and assignment.\n'
 report+='Official reference is archived output, not an official tracker rerun.\n\n'
 for r in chosen:report+=f"{r['variant']}: IDSW={r['IDSW']}, IDF1={float(r['IDF1']):.4f}, HOTA={float(r['HOTA']):.4f}\n"
 report+='\nIMPLEMENTATION DIFFERENCES\n'+''.join(f'{a}: custom {b}; official {c}. {d}.\n' for a,b,c,d in differences)
 report+='\nINTERPRETATION\nThe custom implementation is reproducible but is not an exact ByteTrack reproduction. Aggregate scores alone cannot establish equivalence.\nSpatial output pairing ignores GT and track labels. It does not establish which internal assignment is wrong. Official output smoothing alone can change these pairings.\n\nNEXT\nObtain and run the pinned official implementation with the exact archived wrapper/settings. Log stage candidates, assignments and lifecycle transitions. Align one implementation difference at a time in an isolated adapter before claiming parity. Preserve the original research baseline. Do not retrain the detector for this audit.\n\n'
 report+='မြန်မာလို အကျဉ်းချုပ်\nကိုယ်ပိုင် tracker ကို တူညီသော detections ဖြင့် ပြန်စမ်းရာ scene ၇ ခုလုံးတွင် output အတိအကျ တူပါတယ်။ Numerical controls များလည်း ဖြတ်ပါတယ်။ ဒါက reproducibility ကို ပြပါတယ်။ Official ByteTrack နဲ့ algorithm တူကြောင်းတော့ မသက်သေပြသေးပါဘူး။ State၊ birth threshold၊ matching order နဲ့ output boxes စသည့် ကွာခြားချက်တွေကို တွေ့ထားပါတယ်။ နောက်အဆင့်မှာ pinned official code ကို fresh replay လုပ်ပြီး matching ဆုံးဖြတ်ချက်များကို တစ်ဆင့်ချင်း trace လုပ်ရပါမယ်။\n'
 (OUT/'report.txt').write_text(report)
 print('PASS: saved baseline audit, implementation differences and controls.',flush=True)
if __name__=='__main__':main()

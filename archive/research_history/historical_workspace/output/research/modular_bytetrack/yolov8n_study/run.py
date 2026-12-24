"""Same YOLOv8n detections -> own frozen A-D modules + pinned official ByteTrack.
No built-in Ultralytics tracking API. Evaluation uses audited Identity + CLEAR + HOTA.
"""
import csv,hashlib,importlib.util,json,sys,time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results'
sys.path.insert(0,str(PROJECT));from modular_tracker import Tracker,Config,VARIANTS
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as context
c=context.c
spec=importlib.util.spec_from_file_location('y8_official_pinned',ROOT/'official_replay/run.py');official=importlib.util.module_from_spec(spec);sys.modules[spec.name]=official;spec.loader.exec_module(official)
METHODS=list(VARIANTS)+['official_reference']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def official_tracker(fps):
 official.base.BaseTrack._count=0
 return official.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps)
def official_update(tracker,segment,info):
 # Both sizes equal actual image dimensions -> scale=1: cached boxes already original pixels.
 return tracker.update(segment.astype(np.float32,copy=True),[info['height'],info['width']],[info['height'],info['width']])

def main():
 split=json.loads((c.ARCHIVE/'split_info.json').read_text());detector=json.loads((OUT/'detector_provenance.json').read_text());timing=[];events=[];inventory=[]
 plan=dict(date='2026-11-28',scope='7 previously inspected MOT17 half-validation windows,2652 frames; retrospective analysis, not independent holdout.',detector=detector,methods=METHODS,own_fixed_config=asdict(Config()),own_buffer='max_missed=sourceFPS; original D gap0, no extra lost-low recovery.',official=dict(revision=official.env['byte_revision'],sources=official.changes,arguments=dict(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate='sourceFPS -> max_time_lost=FPS',input='float32 Nx5 original-pixel boxes/conf, image sizes equal actual h,w ->scale1; fresh copied input each frame',output='Native filtered tlwh, full float precision, no area/aspect wrapper filtering',differences='Native xyah filter, score fusion and cost limits, birth threshold.70, strict score boundaries differ from own cxcywh/cardinality-first IoU/birth.60/raw output. Whole-system reference, not exact equivalence.'),source_sha256={str(p):sha(p) for p in [Path(__file__),PROJECT/'modular_tracker.py',PROJECT/'kalman.py',PROJECT/'assignment.py']},comparison='Within detector: same cached inputs for all5 trackers. Across detectors: changes architecture/pretraining/input size/precision/postprocessing together; not isolated YOLOv8-vs-YOLOX architecture effect.',timing='Tracker-only sequential replay excludes detection/cache read/file writing/evaluation. Estimated combined component FPS is not measured end-to-end throughput.')
 c.m.study.save_json(OUT/'plan.json',plan)
 for scene,info in split.items():
  cache=OUT/'cache'/(scene+'.npz');meta=json.loads(cache.with_suffix('.json').read_text());assert sha(cache)==meta['cache_sha256'] and meta['signature']==detector['signature']
  with np.load(cache) as f:boxes,offsets,classes=f['boxes'],f['offsets'],f['class_ids']
  assert (classes==0).all() and len(offsets)==info['validation_frames']+1
  original=boxes.copy();inventory.append(dict(sequence=scene,cache_sha256=sha(cache),frames=info['validation_frames'],detections=len(boxes)))
  for name in METHODS:
   tracker=official_tracker(info['fps']) if name=='official_reference' else Tracker(Config(**VARIANTS[name],max_missed=info['fps']));rows=[];start=time.perf_counter()
   for frame,(aa,zz) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    if name=='official_reference':
     observations=official_update(tracker,boxes[aa:zz],info)
     for t in observations:
      x,y,w,h=t.tlwh;rows.append([frame,t.track_id,float(x),float(y),float(w),float(h),float(t.score),-1,-1,-1])
     assert len({t.track_id for t in observations})==len(observations)
    else:
     for q in tracker.update(boxes[aa:zz]):
      frame_,tid,left,top,right,bottom,score=q;rows.append([frame_,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
   elapsed=time.perf_counter()-start;assert np.array_equal(boxes,original)
   path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=sha(path),cache_sha256=sha(cache)))
   timing.append(dict(sequence=scene,variant=name,frames=info['validation_frames'],tracker_seconds=elapsed,tracker_only_FPS=info['validation_frames']/elapsed))
   if name!='official_reference':events.extend(dict(sequence=scene,variant=name,**q) for q in tracker.events)
   print(scene,name,'outputs',len(rows),'tracking',round(elapsed,3),'s',flush=True)
 c.c.write(OUT/'tracking_timing.csv',timing);c.c.write(OUT/'module_events.csv',events);c.c.write(OUT/'cache_inventory.csv',inventory)
 evaluate(split,timing)
 c.m.study.save_json(OUT/'checks.json',dict(all5_methods_same_inputs=True,all7_scenes_2652_frames=True,all_in_memory_detections_unchanged=True,official_original_pixel_scale1=True,no_native_ultralytics_tracking=True,only_detector_pretrained=True,no_GT_runtime_input=True));c.m.verify_frozen_sources()

def evaluate(split,timing):
 cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=METHODS,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});dataset=cls(cfg);rows=[];switches=[];coverage=[]
 for name in METHODS:
  results={m.get_name():{} for m in metrics};lowhits={}
  for scene,info in split.items():
   path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['prediction_sha256'] and sha(OUT/'cache'/(scene+'.npz'))==meta['cache_sha256'];data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,scene),'pedestrian');hits=[]
   metrics[0].observe_match=lambda f,t,g,v,sw:hits.append((int(f),int(t),int(g),float(v),bool(sw)))
   results['CLEAR'][scene]=metrics[0].eval_sequence(data);results['HOTA'][scene]=metrics[1].eval_sequence(data);results['Identity'][scene]=c.c.evaluation.identity_evaluate(data)
   last={}
   for frame,tid,gid,ov,sw in hits:
    prev=last.get(gid)
    if sw:
     assert prev and prev[0]!=tid;switches.append(dict(sequence=scene,variant=name,frame=frame,original_frame=info['first_original_frame']+frame-1,gt_id=gid,previous_track_id=prev[0],new_track_id=tid,frames_between_matches=frame-prev[1]-1,box_GT_IoU=ov))
    last[gid]=(tid,frame)
   assert sum(s for _,_,_,_,s in hits)==results['CLEAR'][scene]['IDSW']
   gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);low={(int(q[0]),int(q[1])) for q in gt if q[6]!=0 and q[7]==1 and q[8]<.3};seen={(f,g) for f,t,g,v,sw in hits};lowhits[scene]=(len(low),len(low&seen))
   if name=='D_two_stage':
    with np.load(OUT/'cache'/(scene+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
    counts=dict(GT=0,any_detection_support=0,high_detection_support=0,D_FN_no_detection_support=0,D_FN_with_detection_support=0)
    for index in range(info['validation_frames']):
     gboxes=data['gt_dets'][index];gids=data['original_gt_ids'][index];current=boxes[offsets[index]:offsets[index+1]];xyxy=gboxes.copy();np.add(gboxes[:,0],gboxes[:,2],out=xyxy[:,2]);np.add(gboxes[:,1],gboxes[:,3],out=xyxy[:,3]);ov=context.c.m.original.iou_matrix(xyxy,current[:,:4]) if len(gboxes) and len(current) else np.zeros((len(gboxes),len(current)));supported=(ov>=.5).any(1);high_supported=((ov>=.5)&(current[:,4]>=.6)[None]).any(1)
     counts['GT']+=len(gids);counts['any_detection_support']+=int(supported.sum());counts['high_detection_support']+=int(high_supported.sum())
     for j,gid in enumerate(gids):
      if (index+1,int(gid)) not in seen:counts['D_FN_with_detection_support' if supported[j] else 'D_FN_no_detection_support']+=1
    assert counts['D_FN_no_detection_support']+counts['D_FN_with_detection_support']==results['CLEAR'][scene]['CLR_FN'];coverage.append(dict(sequence=scene,**counts))
   print(scene,name,'audited metrics and IDSW events evaluated',flush=True)
  for m in metrics:results[m.get_name()]['COMBINED_SEQ']=m.combine_sequences(results[m.get_name()])
  lowhits['COMBINED_SEQ']=tuple(map(sum,zip(*lowhits.values())))
  for scene in list(split)+['COMBINED_SEQ']:
   clear,hota,identity=(results[n][scene] for n in ['CLEAR','HOTA','Identity']);tt=[q for q in timing if q['variant']==name and (scene=='COMBINED_SEQ' or q['sequence']==scene)];row=dict(sequence=scene,variant=name,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),MOTA=100*float(clear['MOTA']),IDF1=100*float(identity['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),IDTP=int(identity['IDTP']),IDFP=int(identity['IDFP']),IDFN=int(identity['IDFN']),low_visibility_gt=lowhits[scene][0],low_visibility_matched=lowhits[scene][1],tracker_only_FPS=sum(t['frames'] for t in tt)/sum(t['tracker_seconds'] for t in tt));rows.append(row)
 c.c.write(OUT/'metrics.csv',rows);combined=[q for q in rows if q['sequence']=='COMBINED_SEQ'];c.c.write(OUT/'combined_metrics.csv',combined);c.c.write(OUT/'id_switch_events.csv',switches);c.c.write(OUT/'detection_coverage.csv',coverage)
 for q in combined:print(q,flush=True)
if __name__=='__main__':main()

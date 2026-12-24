"""Actual90-frame image-read+YOLOv8n+tracker loops; excludes display/video encoding.
Small warm-filesystem CPU sample, single trial per tracker, not a full-video speed claim.
"""
import csv,json,time
from pathlib import Path
import numpy as np,cv2,torch
import detect as d
import importlib.util,sys
spec=importlib.util.spec_from_file_location('y8_benchmark_runner',Path(__file__).resolve().parent/'run.py');r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)

def main():
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(2);split=json.loads((r.c.ARCHIVE/'split_info.json').read_text());scene='MOT17-02-FRCNN';info=split[scene];frames=90;model=d.YOLO(str(d.WEIGHTS));image=cv2.imread(str(Path.home()/'Downloads/MOT17/train'/scene/'img1'/f"{info['first_original_frame']:06d}.jpg"));model.predict(image,**d.ARGS)
 with np.load(r.OUT/'cache'/(scene+'.npz')) as f:cached,offsets=f['boxes'],f['offsets']
 results=[]
 for name in ['D_two_stage','official_reference']:
  tracker=r.official_tracker(info['fps']) if name=='official_reference' else r.Tracker(r.Config(**r.VARIANTS[name],max_missed=info['fps']));rows=[];predict_total=0.;track_total=0.;read_total=0.;start_all=time.perf_counter()
  for frame in range(1,frames+1):
   original=info['first_original_frame']+frame-1;start=time.perf_counter();image=cv2.imread(str(Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg'));read_total+=time.perf_counter()-start;start=time.perf_counter();result=model.predict(image,**d.ARGS)[0];boxes=np.column_stack((result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy())).astype(np.float32,copy=True);predict_total+=time.perf_counter()-start;assert np.array_equal(boxes,cached[offsets[frame-1]:offsets[frame]])
   start=time.perf_counter()
   if name=='official_reference':
    for t in r.official_update(tracker,boxes,info):rows.append([frame,t.track_id,*map(float,t.tlwh),float(t.score),-1,-1,-1])
   else:
    for q in tracker.update(boxes):
     f,tid,left,top,right,bottom,score=q;rows.append([f,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
   track_total+=time.perf_counter()-start
  wall=time.perf_counter()-start_all;reference=np.loadtxt(r.OUT/'MOT17/trackers'/name/'data'/(scene+'.txt'),delimiter=',',ndmin=2);assert np.array_equal(np.asarray(rows),reference[reference[:,0]<=frames])
  q=dict(sequence=scene,variant=name,frames=frames,image_read_seconds=read_total,predict_and_extract_seconds=predict_total,tracking_and_rows_seconds=track_total,whole_loop_seconds=wall,image_read_detection_tracking_FPS=frames/wall,all90_inputs_and_prediction_prefix_exact=True,scope='Single warm-filesystem CPU trial90frames; JPEG image read+prediction+tracking; no display/encoding; not full2652-frame speed.');results.append(q);print(q,flush=True)
 r.c.c.write(r.OUT/'online_benchmark.csv',results)
if __name__=='__main__':main()

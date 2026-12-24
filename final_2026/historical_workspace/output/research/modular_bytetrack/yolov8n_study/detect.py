"""Pretrained YOLOv8n person detector -> frozen, original-pixel detection caches.
No model training and no Ultralytics tracker used. Config and hashes recorded for replay.
"""
import csv,hashlib,json,os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results'
sys.path.insert(0,str(HERE/'deps'));os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/bytetrack_yolo_config');os.environ['YOLO_AUTOINSTALL']='false'
import cv2,numpy as np,torch,torchvision,ultralytics
from ultralytics import YOLO
WEIGHTS=HERE/'weights/yolov8n.pt'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,data):p.write_text(json.dumps(data,indent=2))
ARGS=dict(imgsz=640,conf=.10,iou=.70,classes=[0],max_det=1000,device='cpu',rect=False,verbose=False,augment=False,save=False)

def main():
 OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(2)
 split=json.loads((ROOT/'official_controlled_comparison_review/split_info.json').read_text());signature=dict(detector='Pretrained COCO YOLOv8n, detection only; not trained/fine-tuned here',weights_sha256=sha(WEIGHTS),weights_source='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt',ultralytics=ultralytics.__version__,torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,opencv=cv2.__version__,arguments=ARGS,device='CPU',dtype='float32',classes='COCO class0 person only',coordinates='Results.boxes.xyxy original image pixel coordinates; no second scaling',adapter_sha256=sha(Path(__file__)),results_source='https://docs.ultralytics.com/modes/predict/',notes='YOLO.predict only. No YOLO.track, no GT inference inputs; same2652 images as previous modular ablation.')
 model=YOLO(str(WEIGHTS));assert model.names[0]=='person';assert next(model.model.parameters()).dtype==torch.float32
 first=next(iter(split));info=split[first];image=cv2.imread(str(Path.home()/'Downloads/MOT17/train'/first/'img1'/f"{info['first_original_frame']:06d}.jpg"));start=time.perf_counter();model.predict(image,**ARGS);warmup=time.perf_counter()-start
 write_json(OUT/'detector_provenance.json',dict(signature=signature,warmup_predict_seconds=warmup));inventory=[]
 for scene,info in split.items():
  target=OUT/'cache'/(scene+'.npz');metadata=target.with_suffix('.json')
  if target.exists() and metadata.exists():
   old=json.loads(metadata.read_text());assert old['signature']==signature and old['cache_sha256']==sha(target);inventory.append(old['inventory']);print(scene,'verified existing cache',flush=True);continue
  chunks=[];classes=[];offsets=[0];images=[];timing=[];previous=json.loads((ROOT/'neural_recovery_reid/results/features'/(scene+'.json')).read_text());oldhash={q['frame']:q['sha256'] for q in previous['image_hashes']}
  for frame in range(1,info['validation_frames']+1):
   original=info['first_original_frame']+frame-1;path=Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg';io_start=time.perf_counter();image=cv2.imread(str(path));io_seconds=time.perf_counter()-io_start;assert image is not None and image.shape[:2]==(info['height'],info['width']);digest=sha(path);assert digest==oldhash[frame]
   start=time.perf_counter();result=model.predict(image,**ARGS)[0];predict_seconds=time.perf_counter()-start;xyxy=result.boxes.xyxy.cpu().numpy().astype(np.float32,copy=True);scores=result.boxes.conf.cpu().numpy().astype(np.float32,copy=True);ids=result.boxes.cls.cpu().numpy().astype(np.int16,copy=True)
   assert (ids==0).all() and np.isfinite(xyxy).all() and (xyxy[:,2:]>xyxy[:,:2]).all() and (scores>=.10).all() and (scores<=1).all();assert (xyxy[:,[0,2]]>=0).all() and (xyxy[:,[0,2]]<=info['width']+1e-3).all() and (xyxy[:,[1,3]]>=0).all() and (xyxy[:,[1,3]]<=info['height']+1e-3).all()
   boxes=np.column_stack((xyxy,scores));chunks.append(boxes);classes.append(ids);offsets.append(offsets[-1]+len(boxes));images.append(dict(frame=frame,original_frame=original,sha256=digest));timing.append(dict(frame=frame,imread_seconds=io_seconds,predict_wall_seconds=predict_seconds,**{k+'_ms':float(v) for k,v in result.speed.items()}))
   if frame%100==0:print(scene,'detections',frame,'/',info['validation_frames'],flush=True)
  boxes=np.concatenate(chunks);np.savez_compressed(target,boxes=boxes,class_ids=np.concatenate(classes),offsets=np.asarray(offsets,dtype=np.int64));predict_total=sum(q['predict_wall_seconds'] for q in timing);inv=dict(sequence=scene,frames=info['validation_frames'],detections=len(boxes),high=int(np.sum(boxes[:,4]>=.6)),low=int(np.sum(boxes[:,4]<.6)),predict_wall_seconds=predict_total,detector_only_FPS=info['validation_frames']/predict_total)
  write_json(metadata,dict(signature=signature,cache_sha256=sha(target),inventory=inv,image_hashes=images,frame_timing=timing));inventory.append(inv);print(scene,'cache saved',inv,flush=True)
 with (OUT/'detector_inventory.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(inventory[0]));w.writeheader();w.writerows(inventory)
 print('DETECTION COMPLETE',sum(q['frames'] for q in inventory),'frames',flush=True)
if __name__=='__main__':main()

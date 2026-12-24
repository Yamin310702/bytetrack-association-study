"""Same YOLOv8n COCO/640/CPU FP32 detector as MOT17; checkpoint every 200 frames."""
import json,os,sys,time
from pathlib import Path
import protocol as p
sys.path.insert(0,str(p.PROJECT/'yolov8n_study/deps'))
os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/bytetrack_yolo_config')
os.environ['YOLO_AUTOINSTALL']='false'
import cv2,numpy as np,torch,torchvision,ultralytics
from ultralytics import YOLO


def main():
    plan=p.verify();torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(2)
    old=json.loads((p.PROJECT/'yolov8n_study/results/detector_provenance.json').read_text())['signature']
    assert p.ARGS==old['arguments']
    for key,value in [('ultralytics',ultralytics.__version__),('torch',torch.__version__),('torchvision',torchvision.__version__),('numpy',np.__version__),('opencv',cv2.__version__)]:
        assert value==old[key],(key,value,old[key])
    signature=dict(detector='Pretrained COCO YOLOv8n',weights_sha256=p.sha(p.WEIGHTS),arguments=p.ARGS,
        versions={k:old[k] for k in ['ultralytics','torch','torchvision','numpy','opencv']},
        dtype='float32',device='cpu',coordinates='original image xyxy',detector_adapter_sha256=p.sha(Path(__file__)))
    p.save(p.OUT/'detector_provenance.json',signature)
    cache_dir=p.OUT/'cache';cache_dir.mkdir(exist_ok=True)
    model=YOLO(str(p.WEIGHTS));assert model.names[0]=='person' and next(model.model.parameters()).dtype==torch.float32
    # Warmup uses a dataset image, with no GT or evaluation feedback.
    first=plan['input_inventory'][0];image=cv2.imread(str(Path(first['image_dir'])/('000001'+first['extension'])))
    model.predict(image,**p.ARGS)
    inventories=[]
    for info in plan['input_inventory']:
        scene=info['sequence'];target=cache_dir/(scene+'.npz');meta=target.with_suffix('.json')
        if target.exists() and meta.exists():
            m=json.loads(meta.read_text());assert m['signature']==signature and m['cache_sha256']==p.sha(target)
            inventories.append(m['inventory']);print(scene,'verified complete cache',flush=True);continue
        shards=cache_dir/'shards'/scene;shards.mkdir(parents=True,exist_ok=True)
        scene_parts=[];image_hashes=[];predict_seconds=0.
        for start in range(1,info['frames']+1,200):
            stop=min(start+199,info['frames']);shard=shards/f'{start:06d}_{stop:06d}.npz';sm=shard.with_suffix('.json')
            if shard.exists() and sm.exists():
                m=json.loads(sm.read_text());assert m['signature']==signature and m['sha256']==p.sha(shard)
                print(scene,'verified shard',start,'-',stop,flush=True)
            else:
                chunks=[];offsets=[0];hashes=[];elapsed=0.
                for frame in range(start,stop+1):
                    path=Path(info['image_dir'])/f'{frame:06d}{info["extension"]}'
                    image=cv2.imread(str(path));assert image is not None and image.shape[:2]==(info['height'],info['width'])
                    before=time.perf_counter();r=model.predict(image,**p.ARGS)[0];elapsed+=time.perf_counter()-before
                    xy=r.boxes.xyxy.cpu().numpy().astype(np.float32,copy=True)
                    sc=r.boxes.conf.cpu().numpy().astype(np.float32,copy=True);cl=r.boxes.cls.cpu().numpy()
                    assert (cl==0).all() and np.isfinite(xy).all() and (xy[:,2:]>xy[:,:2]).all()
                    assert (sc>=.1).all() and (sc<=1).all()
                    assert (xy[:,[0,2]]>=0).all() and (xy[:,[0,2]]<=info['width']+1e-3).all()
                    assert (xy[:,[1,3]]>=0).all() and (xy[:,[1,3]]<=info['height']+1e-3).all()
                    chunks.append(np.c_[xy,sc]);offsets.append(offsets[-1]+len(xy))
                    hashes.append(dict(frame=frame,sha256=p.sha(path)))
                    if frame%100==0:print(scene,'detection',frame,'/',info['frames'],flush=True)
                np.savez_compressed(shard,boxes=np.concatenate(chunks),offsets=np.array(offsets,dtype=np.int64))
                m=dict(signature=signature,sha256=p.sha(shard),start=start,stop=stop,image_hashes=hashes,predict_seconds=elapsed)
                p.save(sm,m)
            with np.load(shard) as f:scene_parts.append((f['boxes'].copy(),f['offsets'].copy()))
            image_hashes.extend(m['image_hashes']);predict_seconds+=m['predict_seconds']
        all_boxes=[];all_offsets=[0]
        for boxes,offsets in scene_parts:
            all_boxes.append(boxes);all_offsets.extend((offsets[1:]+all_offsets[-1]).tolist())
        boxes=np.concatenate(all_boxes);assert len(all_offsets)==info['frames']+1
        assert [q['frame'] for q in image_hashes]==list(range(1,info['frames']+1))
        np.savez_compressed(target,boxes=boxes,offsets=np.array(all_offsets,dtype=np.int64))
        inv=dict(sequence=scene,frames=info['frames'],detections=len(boxes),high=int((boxes[:,4]>=.6).sum()),
            low=int((boxes[:,4]<.6).sum()),predict_seconds=predict_seconds,
            detector_only_FPS=info['frames']/predict_seconds)
        p.save(meta,dict(signature=signature,cache_sha256=p.sha(target),inventory=inv,image_hashes=image_hashes))
        inventories.append(inv);p.write(p.OUT/'detector_inventory.csv',inventories)
        print(scene,'CACHE COMPLETE',info['frames'],'frames',flush=True)
    p.verify();print('ALL 8931 DETECTION FRAMES COMPLETE',flush=True)


if __name__=='__main__':main()

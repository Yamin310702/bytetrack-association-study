"""Cache frozen ReID and matched full-crop HSV features for identical detector rows."""
import json,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
import encoder
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'neural_recovery_study'));import runtime as n
c=n.c

def main():
 cv2.setNumThreads(2);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);OUT.mkdir(exist_ok=True);(OUT/'features').mkdir(exist_ok=True);model=encoder.build();split=json.loads((c.ARCHIVE/'split_info.json').read_text());allrows=[]
 sig=dict(architecture='Official OSNet x0.25',revision=json.loads((HERE/'vendor/commit.json').read_text())['sha'],training_source='Authors model-zoo: MSMT17 combineall=True,4101 classes; distinct from MOT17',checkpoint_sha256=c.m.study.sha256(encoder.WEIGHTS),source_sha256=c.m.study.sha256(HERE/'vendor/osnet.py'),preprocess_source_sha256=c.m.study.sha256(HERE/'encoder.py'),preprocess='Full detector box clipped floor/ceil, minimum4x8; RGB PIL bilinear128x256, float/255, ImageNet mean/std; L2-normalized512D eval embedding. No GT crops, no fine tuning.',HSV_control='Same full detector crop as ReID,128-bin HSV8x4x4 L1 histogram',torch_version=torch.__version__,device='CPU',frozen=True,source_url='https://github.com/KaiyangZhou/deep-person-reid',weights_source='https://drive.google.com/file/d/1Kkx2zW89jq_NETu4u42CFZTMVD5Hwm6e/view')
 (OUT/'encoder_provenance.json').write_text(json.dumps(sig,indent=2))
 for scene,info in split.items():
  target=OUT/'features'/(scene+'.npz');metadata=target.with_suffix('.json');cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
  if target.exists() and metadata.exists():
   saved=json.loads(metadata.read_text());assert saved['encoder_signature']==sig and saved['feature_sha256']==c.m.study.sha256(target) and saved['detection_cache_sha256']==c.m.study.sha256(cache);allrows.append(saved['inventory']);print(scene,'verified existing feature cache',flush=True);continue
  with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
  reid=np.zeros((len(boxes),512),dtype=np.float32);hsv=np.zeros((len(boxes),128),dtype=np.float32);queue=[];indices=[];image_hashes=[];started=time.time()
  prior=json.loads((ROOT/'neural_recovery_appearance/results/features'/(scene+'.json')).read_text());oldimages={q['frame']:q['sha256'] for q in prior['image_hashes']}
  def flush():
   if not queue:return
   with torch.inference_mode():v=model(torch.stack(queue));v=torch.nn.functional.normalize(v,p=2,dim=1).numpy().copy()
   assert np.isfinite(v).all();reid[np.asarray(indices)]=v;queue.clear();indices.clear()
  for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   original=info['first_original_frame']+frame-1;path=Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg';image=cv2.imread(str(path));assert image is not None,path;sha=c.m.study.sha256(path);assert sha==oldimages[frame];image_hashes.append(dict(frame=frame,original_frame=original,sha256=sha))
   for j in range(a,z):
    crop=encoder.crop(image,boxes[j,:4])
    if crop is None:continue
    hsv[j]=encoder.hsv_full(crop);queue.append(encoder.preprocess(crop));indices.append(j)
    if len(queue)==64:flush()
   if frame%100==0:print(scene,'features',frame,'/',info['validation_frames'],'elapsed',round(time.time()-started,1),'s',flush=True)
  flush();np.savez_compressed(target,reid=reid,hsv=hsv)
  valid=np.linalg.norm(reid,axis=1)>0;assert np.allclose(np.linalg.norm(reid[valid],axis=1),1,atol=1e-5)
  inventory=dict(sequence=scene,detections=len(boxes),valid_embeddings=int(valid.sum()),frames=info['validation_frames'],elapsed_seconds=time.time()-started)
  c.m.study.save_json(metadata,dict(encoder_signature=sig,detection_cache_sha256=c.m.study.sha256(cache),feature_sha256=c.m.study.sha256(target),image_hashes=image_hashes,inventory=inventory));allrows.append(inventory);print(scene,'feature cache saved',inventory,flush=True)
 c.c.write(OUT/'feature_inventory.csv',allrows);c.m.verify_frozen_sources()
if __name__=='__main__':main()

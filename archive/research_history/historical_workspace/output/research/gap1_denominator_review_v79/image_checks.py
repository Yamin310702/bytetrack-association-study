"""Offline background-motion diagnostics and exact cached-frame detector replay.
Registration and GT masks are audit-only; no tracking or threshold changes.
"""
import boot as b
import numpy as np,torch,cv2,json,collections
from assignment import iou_matrix
def warp_box(box,A):
 x,y,x2,y2=box;corners=np.array([[x,y,1],[x2,y,1],[x2,y2,1],[x,y2,1]]);q=corners@A.T;return np.r_[q.min(0),q.max(0)]
def background_flow(source,target,gt_source,gt_target):
 h,w=source.shape[:2];mask=np.full((h,w),255,np.uint8)
 for row in gt_source:
  x,y,bw,bh=row[2:6];cv2.rectangle(mask,(max(int(x)-15,0),max(int(y)-15,0)),(min(int(x+bw)+15,w-1),min(int(y+bh)+15,h-1)),0,-1)
 gray0=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY);gray1=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY);p=cv2.goodFeaturesToTrack(gray0,maxCorners=1500,qualityLevel=.01,minDistance=8,mask=mask,blockSize=7)
 if p is None:return dict(available=False,reason='no_background_features')
 q,status,error=cv2.calcOpticalFlowPyrLK(gray0,gray1,p,None,winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));back,st2,err2=cv2.calcOpticalFlowPyrLK(gray1,gray0,q,None,winSize=(31,31),maxLevel=4);a=p[:,0];z=q[:,0];fb=np.linalg.norm(back[:,0]-a,axis=1);keep=status[:,0].astype(bool)&st2[:,0].astype(bool)&(fb<1.)&(z[:,0]>=0)&(z[:,0]<w)&(z[:,1]>=0)&(z[:,1]<h)
 for row in gt_target:
  x,y,bw,bh=row[2:6];keep&=~((z[:,0]>=x-15)&(z[:,0]<=x+bw+15)&(z[:,1]>=y-15)&(z[:,1]<=y+bh+15))
 a,z=a[keep],z[keep]
 if len(a)<12:return dict(available=False,reason='too_few_background_tracks',tracked=int(len(a)))
 cv2.setRNGSeed(0);A,inliers=cv2.estimateAffinePartial2D(a,z,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=2000,confidence=.99,refineIters=10)
 if A is None:return dict(available=False,reason='registration_failed',tracked=int(len(a)))
 ins=inliers[:,0].astype(bool);motion=z[ins]-a[ins];res=np.linalg.norm((np.c_[a[ins],np.ones(ins.sum())]@A.T)-z[ins],axis=1);return dict(available=True,affine=A.tolist(),tracked=int(len(a)),inliers=int(ins.sum()),inlier_fraction=float(ins.mean()),median_flow= np.median(motion,axis=0).tolist(),median_inlier_residual=float(np.median(res)),scale=float(np.hypot(A[0,0],A[1,0])))
def main():
 p=b.verify();torch.set_num_threads(1);cv2.setNumThreads(1);geometry=json.loads((b.OUT/'gap1_geometry.json').read_text());flow_cache={};flowchecks=[];gtcache={}
 for row in geometry:
  seq=row['sequence'];key=(seq,row['source_original_frame'],row['original_frame']);path=b.Path(row['image_dir']);s=cv2.imread(str(path/f"{key[1]:06d}.jpg"));t=cv2.imread(str(path/f"{key[2]:06d}.jpg"));assert s is not None and t is not None and s.shape==t.shape and s.shape[:2]==(row['height'],row['width'])
  if seq not in gtcache:gtcache[seq]=np.loadtxt(next(e['GT'] for e in p['inputs'] if e['sequence']==seq),delimiter=',',ndmin=2)
  if key not in flow_cache:
   gt=gtcache[seq];flow_cache[key]=background_flow(s,t,gt[gt[:,0]==key[1]],gt[gt[:,0]==key[2]])
  fl=flow_cache[key];best=row['best_edge'];new=dict(seed=row['seed'],sequence=seq,original_frame=row['original_frame'],GT=row['GT'],blocked=row['IoU_gate_blocked'],background=fl)
  if fl['available']:
   A=np.array(fl['affine']);wb=warp_box(row['source_box'],A);camera_IoU=float(iou_matrix([wb],[best['box']])[0,0]);sc=(np.array(row['source_box'][:2])+row['source_box'][2:])/2;tc=(np.array(best['box'][:2])+best['box'][2:])/2;pc=(np.array(row['matching_prediction'][:2])+row['matching_prediction'][2:])/2;flow_here=A@np.r_[sc,1.]-sc;new.update(camera_warped_last_box=wb.tolist(),camera_warped_IoU=camera_IoU,last_box_IoU=float(iou_matrix([row['source_box']],[best['box']])[0,0]),KF_IoU=best['IoU'],det_center_displacement=(tc-sc).tolist(),KF_center_displacement=(pc-sc).tolist(),background_motion_at_source=flow_here.tolist(),relative_detection_motion=(tc-sc-flow_here).tolist(),camera_warp_passes_original_gate=camera_IoU>=best['minimum'])
  flowchecks.append(new)
 b.save(b.OUT/'background_motion.json',flowchecks)
 # Reconstruct the exact detector architecture, use only its pinned detector tensors.
 shared=b.module('v79_shared_architecture',b.ROOT/'shared_yolov8_motion/model.py');from ultralytics.utils.nms import non_max_suppression
 detector_entries=json.loads((b.ROOT/'rejection_preservation_v71/results/plan.json').read_text())['detectors'];fresh=[]
 for seed in p['seeds']:
  entry=next(e for e in detector_entries if e['seed']==seed);assert b.sha(entry['path'])==entry['sha256'];m=shared.SharedMotionModel();state=torch.load(entry['path'],map_location='cpu',weights_only=False)['state_dict'];m.detector.load_state_dict({k[len('detector.'):]:v for k,v in state.items() if k.startswith('detector.')},strict=True);m.detector.eval().requires_grad_(False)
  for e in [e for e in p['inputs'] if e['seed']==seed]:
   seq=e['sequence'];offset=e['info']['first_original_frame']-1;focus=[r for r in geometry if r['seed']==seed and r['sequence']==seq and r['IoU_gate_blocked']];frames=sorted({r['frame']+delta for r in focus for delta in [-2,-1,0,1] if 1<=r['frame']+delta<=e['info']['validation_frames']})
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   for local in frames:
    original=local+offset;path=b.Path(e['GT']).parents[1]/'img1'/f'{original:06d}.jpg';im=cv2.imread(str(path));assert im is not None;h,w=im.shape[:2];scale=min(640/h,640/w);rw,rh=round(w*scale),round(h*scale);left,top=(640-rw)//2,(640-rh)//2;canvas=np.full((640,640,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(im,(rw,rh));x=torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255
    with torch.inference_mode():raw=m.detector(x);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;det=non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0];boxes=det[:,:5].cpu().numpy().copy()
    boxes[:,[0,2]]=(boxes[:,[0,2]]-left)/(rw/w);boxes[:,[1,3]]=(boxes[:,[1,3]]-top)/(rh/h);boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h);boxes=boxes[(boxes[:,2:4]>boxes[:,:2]).all(1)];lo,hi=z['offsets'][local-1:local+1];cached=z['boxes'][lo:hi];exact=boxes.shape==cached.shape and np.array_equal(boxes,cached);err=float(np.abs(boxes-cached).max()) if boxes.shape==cached.shape and boxes.size else None;fresh.append(dict(seed=seed,sequence=seq,local_frame=local,original_frame=original,image_width=w,image_height=h,letterbox_sx=rw/w,letterbox_sy=rh/h,left=left,top=top,boxes=len(boxes),cached_boxes=len(cached),boxes_byte_exact=exact,max_abs_error=err,image_sha256=b.sha(path)));print('FRESH DETECTOR',seed,seq,original,exact,err,flush=True)
   assert b.sha(entry['path'])==entry['sha256']
 b.save(b.OUT/'fresh_detector_checks.json',fresh);b.verify()
if __name__=='__main__':main()

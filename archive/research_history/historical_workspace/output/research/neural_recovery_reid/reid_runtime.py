"""Fixed IoU .50 association with frozen ReID or same-crop HSV similarity."""
import importlib.util,sys,types
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'neural_recovery_appearance'));import appearance_runtime as prior
n=prior.n;c=n.c;PairMLP=prior.PairMLP

def load_features(scene):
 with np.load(c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
 with np.load(HERE/'results/features'/(scene+'.npz')) as f:features={'reid':f['reid'],'hsv_full':f['hsv']}
 return boxes,offsets,features

def create_base(scene,fps,data,descriptor):
 mod,t=n.create_base('recovery',fps);parent=mod.Track;boxes,offsets,allfeatures=data;features=allfeatures[descriptor]
 class DescriptorTrack(parent):
  def __init__(self,tid,det,frame):
   super().__init__(tid,det,frame);self.template=t.descriptor_features[id(det)].copy();self.template_owner=t;self.template_last_update=frame
  def update(self,det,frame,*,high):
   super().update(det,frame,high=high);feat=t.descriptor_features[id(det)]
   if high and np.linalg.norm(feat)>0:
    if np.linalg.norm(self.template)==0:self.template=feat.copy()
    else:
     self.template*=.9;self.template+=.1*feat
     if descriptor=='reid':self.template/=float(np.linalg.norm(self.template))
     else:self.template/=float(self.template.sum())
    self.template_last_update=frame
 mod.Track=DescriptorTrack;previous=t.update
 def update(self,dets):
  frame=self.frame+1;a,z=offsets[frame-1:frame+1];assert len(dets)==z-a
  for d,v in zip(dets,boxes[a:z],strict=True):assert np.array_equal(d.xyxy,v[:4]) and d.score==float(v[4])
  self.descriptor_features={id(d):feat for d,feat in zip(dets,features[a:z],strict=True)}
  return previous(dets)
 t.update=types.MethodType(update,t);return mod,t

def pair_features(tracks,dets,pred,frame,fps,descriptor):
 pairs,b,h,ll,ov=n.features(tracks,dets,pred,frame,fps);extra=np.zeros((len(pairs),2),dtype=np.float32)
 for k,(i,j) in enumerate(pairs):
  track=tracks[i];assert track.template_last_update<frame;template=track.template;feat=track.template_owner.descriptor_features[id(dets[j])]
  if np.linalg.norm(template)>0 and np.linalg.norm(feat)>0:
   similarity=float(template@feat) if descriptor=='reid' else float(np.sqrt(template)@np.sqrt(feat));extra[k]=[float(np.clip(similarity,0,1)),1.]
 return pairs,np.concatenate((b,extra),axis=1),h,ll,ov

def create(scene,fps,data,kind,model=None,scaler=None,threshold=.5):
 descriptor='hsv_full' if kind=='hsv_full' else 'reid';mod,t=create_base(scene,fps,data,descriptor);t.events=[]
 if kind=='none':t.low_recovery_gap=0;return mod,t
 def assign(tracks,dets,pred,min_iou,min_scores):
  pairs,b,h,ll,ov=pair_features(tracks,dets,pred,t.frame,fps,descriptor)
  if not pairs:return []
  appearance=b[:,-2:].copy()
  if kind=='geometry_matched':b[:,-2:]=0
  if kind=='reid_tuned':scores=np.array([.75*ov[i,j]+.25*appearance[k,0] if appearance[k,1] else ov[i,j] for k,(i,j) in enumerate(pairs)])
  else:
   with torch.inference_mode():scores=torch.sigmoid(model(*n.transform(b,h,ll,scaler))).numpy().copy()
  cost=np.full(ov.shape,10.)
  for (i,j),s in zip(pairs,scores,strict=True):
   if s>=threshold:cost[i,j]=1-float(s)
  _,cols,_=n.r.x.lap.lapjv(cost,extend_cost=True,cost_limit=1-threshold);result=[(i,int(j)) for i,j in enumerate(cols) if j>=0 and cost[i,j]<10.];sm={p:float(s) for p,s in zip(pairs,scores,strict=True)}
  for i,j in result:t.events.append(dict(frame=t.frame,track_id=tracks[i].id,score=sm[i,j],IoU=float(ov[i,j]),gap=t.frame-tracks[i].last_seen-1))
  return result
 mod.recovery_assign=assign;return mod,t

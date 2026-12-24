"""IoU .50 learned association with optional causal HSV appearance cues."""
import importlib.util,sys,types
from pathlib import Path
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'neural_recovery_study'));import runtime as n
spec=importlib.util.spec_from_file_location('hsv_descriptor_source',ROOT/'appearance_study/appearance.py');hsv=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hsv;spec.loader.exec_module(hsv)
c=n.c
class PairMLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(52,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,b,h,lengths):
        mask=(torch.arange(n.HISTORY,device=h.device)[None]<lengths[:,None]).float()
        return self.net(torch.cat((b,h.flatten(1),mask),dim=1)).squeeze(1)

def create_base(scene,fps,feature_data):
    mod,t=n.create_base('recovery',fps);parent=mod.Track
    class ColorTrack(parent):
        def __init__(self,tid,det,frame):
            super().__init__(tid,det,frame);self.color_template=t.color_features[id(det)].copy();self.color_owner=t;self.color_last_update=frame
        def update(self,det,frame,*,high):
            super().update(det,frame,high=high);feat=t.color_features[id(det)]
            if high and feat.sum()>0:
                if self.color_template.sum()==0:self.color_template=feat.copy()
                else:
                    self.color_template*=.9;self.color_template+=.1*feat;self.color_template/=float(self.color_template.sum())
                self.color_last_update=frame
    mod.Track=ColorTrack;previous=t.update;feature_boxes,feature_offsets,features=feature_data
    def update(self,dets):
        frame=self.frame+1;a,b=feature_offsets[frame-1:frame+1];assert len(dets)==b-a
        for d,v in zip(dets,feature_boxes[a:b],strict=True):assert np.array_equal(d.xyxy,v[:4]) and d.score==float(v[4])
        self.color_features={id(d):feat for d,feat in zip(dets,features[a:b],strict=True)}
        return previous(dets)
    t.update=types.MethodType(update,t)
    return mod,t

def pair_features(tracks,dets,pred,frame,fps):
    pairs,b,h,lengths,overlap=n.features(tracks,dets,pred,frame,fps);extra=np.zeros((len(pairs),2),dtype=np.float32)
    for k,(i,j) in enumerate(pairs):
        track=tracks[i];assert track.color_last_update<frame
        template=track.color_template;feat=track.color_owner.color_features[id(dets[j])]
        if template.sum()>0 and feat.sum()>0:extra[k]=[float(np.clip(np.sqrt(template)@np.sqrt(feat),0,1)),1.]
    return pairs,np.concatenate((b,extra),axis=1),h,lengths,overlap

def create(scene,fps,feature_data,kind,model=None,scaler=None,threshold=.5):
    mod,t=create_base(scene,fps,feature_data);t.events=[]
    if kind=='none':t.low_recovery_gap=0;return mod,t
    def assign(tracks,dets,pred,min_iou,min_scores):
        pairs,b,h,ll,ov=pair_features(tracks,dets,pred,t.frame,fps)
        if not pairs:return []
        appearance=b[:,-2:].copy()
        if kind=='geometry_matched':b[:,-2:]=0
        if kind=='hsv_tuned':
            scores=np.array([(.75*ov[i,j]+.25*appearance[k,0]) if appearance[k,1] else ov[i,j] for k,(i,j) in enumerate(pairs)])
        else:
            with torch.inference_mode():scores=torch.sigmoid(model(*n.transform(b,h,ll,scaler))).numpy().copy()
        cost=np.full(ov.shape,10.)
        for (i,j),s in zip(pairs,scores,strict=True):
            if s>=threshold:cost[i,j]=1-float(s)
        _,cols,_=n.r.x.lap.lapjv(cost,extend_cost=True,cost_limit=1-threshold);result=[(i,int(j)) for i,j in enumerate(cols) if j>=0 and cost[i,j]<10.];scoremap={p:float(s) for p,s in zip(pairs,scores,strict=True)}
        for i,j in result:t.events.append(dict(frame=t.frame,track_id=tracks[i].id,score=scoremap[i,j],IoU=float(ov[i,j]),gap=t.frame-tracks[i].last_seen-1))
        return result
    mod.recovery_assign=assign;return mod,t

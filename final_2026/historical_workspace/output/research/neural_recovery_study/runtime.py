"""Online-only features and small learned recovery scorers. No GT dependency here."""
import importlib.util,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('neural_fixed_recovery_context',ROOT/'lost_recovery_controlled/run.py')
r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
c=r.c
HISTORY=5
BASE_NAMES=['IoU','dx_over_height','dy_over_height','log_width_ratio','log_height_ratio','detection_score','gap_over_fps','since_high_over_fps','log1p_mahalanobis_d2','innovation_sigma_x_over_height','innovation_sigma_y_over_height','vx_over_height','vy_over_height','row_IoU_margin','column_IoU_margin']
HIST_NAMES=['past_dx_to_candidate_over_height','past_dy_to_candidate_over_height','past_log_width_ratio','past_log_height_ratio','past_score','past_age_over_fps']

def create_base(mode,fps):
    mod,t=r.create('control' if mode=='none' else 'buffer_iou',fps)
    parent=mod.Track
    class HistoryTrack(parent):
        def __init__(self,tid,detection,frame):
            super().__init__(tid,detection,frame)
            self.observed_history=[(frame,detection.xyxy.copy(),float(detection.score))]
        def update(self,detection,frame,*,high):
            super().update(detection,frame,high=high)
            self.observed_history.append((frame,detection.xyxy.copy(),float(detection.score)))
            self.observed_history=self.observed_history[-HISTORY:]
    mod.Track=HistoryTrack
    return mod,t

def features(tracks,dets,predictions,frame,fps):
    """Features of every IoU>=.50 eligible lost pair; only current/past observations."""
    if not tracks or not dets:return [],np.empty((0,15)),np.empty((0,HISTORY,6)),np.empty(0,dtype=np.int64),np.zeros((len(tracks),len(dets)))
    b=np.stack([d.xyxy for d in dets]);p=np.stack([predictions[t.id] for t in tracks]);ov=c.m.original.iou_matrix(p,b)
    allowed=(ov>=.50)&(np.array([d.score for d in dets])[None]>=.10)
    pairs=list(zip(*np.nonzero(allowed)));masked=np.where(allowed,ov,0.)
    rows=np.sort(masked,axis=1);cols=np.sort(masked,axis=0)
    row_margin=np.subtract(rows[:,-1],rows[:,-2] if rows.shape[1]>1 else 0.)
    col_margin=np.subtract(cols[-1],cols[-2] if cols.shape[0]>1 else 0.)
    base=[];history=[];lengths=[]
    for i,j in pairs:
        t,d=tracks[i],dets[j];pb=predictions[t.id];h=max(float(pb[3]-pb[1]),1.);w=max(float(pb[2]-pb[0]),1.)
        dc=(d.xyxy[:2]+d.xyxy[2:])*.5;pc=(pb[:2]+pb[2:])*.5
        dw=max(float(d.xyxy[2]-d.xyxy[0]),1.);dh=max(float(d.xyxy[3]-d.xyxy[1]),1.)
        _,ma,s=r.motion_distance(t,d.xyxy[None]);state=t.filter.statePre[:,0]
        base.append([ov[i,j],(dc[0]-pc[0])/h,(dc[1]-pc[1])/h,np.log(dw/w),np.log(dh/h),d.score,(frame-t.last_seen-1)/fps,(frame-t.last_high)/fps,np.log1p(max(0.,float(ma[0]))),np.sqrt(s[0,0])/h,np.sqrt(s[1,1])/h,state[4]/h,state[5]/h,row_margin[i],col_margin[j]])
        past=t.observed_history[-HISTORY:];arr=np.zeros((HISTORY,6),dtype=np.float32)
        for k,(f,box,score) in enumerate(past):
            center=(box[:2]+box[2:])*.5;ww=max(float(box[2]-box[0]),1.);hh=max(float(box[3]-box[1]),1.)
            arr[k]=[(center[0]-dc[0])/h,(center[1]-dc[1])/h,np.log(ww/dw),np.log(hh/dh),score,(frame-f)/fps]
        history.append(arr);lengths.append(len(past))
    return [(int(i),int(j)) for i,j in pairs],np.asarray(base,dtype=np.float32).reshape(-1,15),np.asarray(history,dtype=np.float32).reshape(-1,HISTORY,6),np.array(lengths,dtype=np.int64),ov

class MLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(15+HISTORY*6+HISTORY,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,b,h,lengths):
        mask=(torch.arange(HISTORY,device=h.device)[None]<lengths[:,None]).float()
        return self.net(torch.cat((b,h.flatten(1),mask),dim=1)).squeeze(1)
class GRU(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(6,16,batch_first=True);self.head=nn.Sequential(nn.Linear(15+16,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,b,h,lengths):
        sequence=pack_padded_sequence(h,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,state=self.gru(sequence)
        return self.head(torch.cat((b,state[-1]),dim=1)).squeeze(1)

def fit_scaler(b,h,lengths):
    mask=np.arange(HISTORY)[None]<lengths[:,None];valid=h[mask]
    return dict(base_mean=b.mean(0),base_std=np.maximum(b.std(0),.05),history_mean=valid.mean(0),history_std=np.maximum(valid.std(0),.05))
def transform(b,h,lengths,scaler):
    bb=np.clip(np.subtract(b,scaler['base_mean'])/scaler['base_std'],-10,10).astype(np.float32)
    hh=np.clip(np.subtract(h,scaler['history_mean'])/scaler['history_std'],-10,10).astype(np.float32)
    hh[~(np.arange(HISTORY)[None]<lengths[:,None])]=0
    return torch.from_numpy(bb),torch.from_numpy(hh),torch.from_numpy(lengths.astype(np.int64))

def learned_tracker(fps,kind='none',model=None,scaler=None,threshold=.5):
    mod,t=create_base('none' if kind=='none' else 'recovery',fps)
    # Pure IoU-cardinality control uses exactly the prior code.
    if kind in ('none','iou_cardinal'):return mod,t
    def assign(tracks,dets,predictions,min_iou,min_scores):
        pairs,b,h,lengths,overlap=features(tracks,dets,predictions,t.frame,fps)
        if not pairs:return []
        if kind in ('iou_lap050','iou_tuned'):scores=np.array([overlap[i,j] for i,j in pairs])
        else:
            with torch.inference_mode():scores=torch.sigmoid(model(*transform(b,h,lengths,scaler))).numpy().copy()
        cost=np.full(overlap.shape,10.,dtype=float)
        for (i,j),score in zip(pairs,scores,strict=True):
            if score>=threshold:cost[i,j]=1-float(score)
        _,columns,_=r.x.lap.lapjv(cost,extend_cost=True,cost_limit=1-threshold)
        result=[(i,int(j)) for i,j in enumerate(columns) if j>=0 and cost[i,j]<10.]
        t.neural_counts['candidate_edges']+=len(pairs);t.neural_counts['rejected_by_score']+=int(np.sum(scores<threshold));t.neural_counts['selected']+=len(result)
        scoremap={pair:float(s) for pair,s in zip(pairs,scores,strict=True)}
        for i,j in result:t.neural_events.append(dict(frame=t.frame,track_id=tracks[i].id,score=scoremap[i,j],IoU=float(overlap[i,j]),gap=t.frame-tracks[i].last_seen-1))
        return result
    from collections import Counter
    t.neural_counts=Counter();t.neural_events=[];mod.recovery_assign=assign
    return mod,t

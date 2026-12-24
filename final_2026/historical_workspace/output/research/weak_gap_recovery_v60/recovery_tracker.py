"""Own KF stages with frozen appearance prior and learned candidate/no-match association."""
from features import make,assign
from weak_rules import weak_mask
from gate import expand_gate
from dataclasses import dataclass,field
import numpy as np
from kalman import KalmanFilter
from assignment import iou_matrix,match_overlaps,hungarian
from matching_geometry import hold_observed_size
from size_tracker import Config

@dataclass
class Track:
    id:int
    box:object
    filter:object
    last_seen:int
    confirmed:bool
    state:str='tracked'
    history:list=field(default_factory=list)
    vector:object=None

class Tracker:
    def __init__(self,fps,arm="IoU",scorer=None,observer=None,max_low_gap=1,gate_mode="baseline",weak_mode="off"):
        if weak_mode not in ["off","raw","safe","safe_chain"]:raise ValueError("Invalid weak_mode")
        self.weak_mode=weak_mode;self.weak_audits=[];self.weak_continuations=set()
        self.gate_mode=gate_mode;self.gate_stats=[]
        if type(max_low_gap) is not int or max_low_gap<0:raise ValueError('max_low_gap must be a nonnegative integer')
        self.config=Config(max_missed=int(fps),low_recovery_gap=max_low_gap,hold_lost_size=True)
        self.fps=fps;self.arm=arm;self.scorer=scorer;self.observer=observer;self.gallery={};self.frame=0;self.next_id=1;self.tracks=[];self.events=[];self.id_audits=[]
    def update(self,detections,vectors,centres=None):
        d=np.asarray(detections,dtype=float).reshape(-1,5);vectors=np.asarray(vectors,np.float32).reshape(-1,512);assert len(d)==len(vectors)
        centres={} if centres is None else centres
        self.frame+=1;cfg=self.config
        self.tracks=[t for t in self.tracks if self.frame-t.last_seen-1<=(cfg.max_missed if t.confirmed else 0)]
        predictions={t.id:t.filter.predict() for t in self.tracks}
        for t in self.tracks:
            if t.confirmed and t.state=='lost':predictions[t.id]=hold_observed_size(predictions[t.id],t.box)
            if t.id in centres:
                b=predictions[t.id];delta=np.asarray(centres[t.id])-(b[:2]+b[2:])/2;predictions[t.id]=b+np.tile(delta,2)
        high=np.flatnonzero(d[:,4]>=cfg.high).tolist();low=np.flatnonzero((d[:,4]>=cfg.low)&(d[:,4]<cfg.high)).tolist()
        weak=np.flatnonzero((d[:,4]>=.08)&(d[:,4]<cfg.low)).tolist()
        used_tracks=set();used_dets=set();outputs=[]
        def update_track(t,k,stage,overlap):
            if stage=='weak_recovery':self.weak_continuations.add(t.id)
            else:self.weak_continuations.discard(t.id)
            elapsed=self.frame-t.last_seen;t.filter.update(d[k,:4]);t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])))
            t.vector=vectors[k].copy();t.box=d[k,:4].copy();t.last_seen=self.frame;t.confirmed=True;t.state='tracked'
            used_tracks.add(t.id);used_dets.add(k);outputs.append([self.frame,t.id,*t.box,float(d[k,4])])
            self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage=stage,IoU=float(overlap),elapsed=elapsed))
        def stage(pool,indices,minimum,stage_name):
            if not pool or not indices:return
            overlap=iou_matrix([predictions[t.id] for t in pool],d[indices,:4])
            allowed=overlap>=minimum
            if self.gate_mode!="baseline" and stage_name in ["high","recovery"]:
                allowed,stats=expand_gate(allowed,pool,indices,d,vectors,self.gallery,self.frame,self.gate_mode)
                self.gate_stats.append(dict(frame=self.frame,stage=stage_name,**stats))
            if stage_name!='confirmation' and (self.arm not in ['IoU','Geometry'] or self.observer is not None):
                pf,qf,cos,modelmask=make(pool,indices,d,vectors,predictions,self.gallery,self.frame,self.fps,overlap,allowed)
                base=np.log(np.maximum(overlap,1e-8)/minimum)
                appearance=np.where(modelmask,np.log(np.maximum(cos,1e-8)/.8),base)
                if self.observer is not None:self.observer(self.frame,stage_name,pool,indices,pf,qf,modelmask,appearance,allowed,self.gallery)
            if self.arm=='Geometry' and self.observer is None:base=np.log(np.maximum(overlap,1e-8)/minimum)
            if self.arm=='IoU' or stage_name=='confirmation':pairs=match_overlaps(overlap,minimum,cfg.assignment)
            else:
                reward=base.copy() if self.arm=='Geometry' else appearance.copy()
                if self.arm=='Learned':
                    dp,dq=self.scorer(pf,qf);reward[modelmask]+= (dp-dq[:,None])[modelmask]
                details=[]
                if stage_name=='weak_recovery':allowed,details=weak_mask(reward,allowed,modelmask,pf,self.weak_mode)
                pairs=assign(reward,allowed)
                if stage_name=='weak_recovery':
                    chosen=set(pairs)
                    for r in details:
                        i,j=r['row'],r['column'];t=pool[i];k=indices[j];when=self.gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when)
                        self.weak_audits.append(dict(frame=self.frame,track_id=t.id,source_frame=t.last_seen,source_box=t.box.tolist(),source_history=[[h[0],h[1].tolist()] for h in t.history[-2:]],gallery_frame=when,gallery_box=gh[1].tolist(),gap=self.frame-t.last_seen-1,det_index=k,det_box=d[k,:4].tolist(),det_score=float(d[k,4]),IoU=float(overlap[i,j]),assigned=(i,j) in chosen,**r))
            for i,j in pairs:update_track(pool[i],indices[j],stage_name,overlap[i,j])
        stage([t for t in self.tracks if t.confirmed],high,cfg.high_iou,'high')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and t.last_seen==self.frame-1],low,cfg.low_iou,'low')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and 1<=self.frame-t.last_seen-1<=cfg.low_recovery_gap],
            [k for k in low if k not in used_dets],cfg.low_iou,'recovery')
        stage([t for t in self.tracks if not t.confirmed],[k for k in high if k not in used_dets],cfg.high_iou,'confirmation')
        if self.weak_mode!='off':stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and (self.frame-t.last_seen-1==1 or (self.weak_mode=='safe_chain' and self.frame-t.last_seen-1==0 and t.id in self.weak_continuations))],weak,cfg.low_iou,'weak_recovery')
        self.tracks=[t for t in self.tracks if t.confirmed]
        for t in self.tracks:
            if t.id not in used_tracks:t.state='lost'
        for k in high:
            if k in used_dets:continue
            b=d[k,:4].copy();t=Track(self.next_id,b,KalmanFilter(b),self.frame,self.frame==1,history=[(self.frame,b.copy(),float(d[k,4]))],vector=vectors[k].copy())
            self.next_id+=1;self.tracks.append(t);self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage='birth',IoU=''))
            if t.confirmed:outputs.append([self.frame,t.id,*b,float(d[k,4])])
        for event in self.events:
            if event['frame']!=self.frame or event['stage'] not in ['birth','high','confirmation']:continue
            k=event['det_index'];tid=event['track_id'];value=vectors[k].copy()
            if np.linalg.norm(value)==0:continue
            ema=value.copy()
            if tid in self.gallery:
                ema=.9*self.gallery[tid][0]+.1*value;ema/=np.linalg.norm(ema)
            self.gallery[tid]=(ema,value,self.frame)
        assert len({q[1] for q in outputs})==len(outputs)
        return outputs

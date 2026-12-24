"""GT-free shadow tracklets; ordinary confirmed associations have first priority."""
import numpy as np
from assignment import iou_matrix
from features import assign
from kalman import KalmanFilter

class Pending:
 def __init__(self,mode):
  if mode not in ['off','tentative3','low_tracklet3','low_tracklet5']:raise ValueError('Unknown pending mode')
  self.mode=mode;self.N=5 if mode=='low_tracklet5' else 3;self.shadow={};self.logs=[];self.pred={};self.stats={}
 def log(self,kind,frame,**kw):
  self.stats[kind]=self.stats.get(kind,0)+1;self.logs.append(dict(kind=kind,frame=frame,**kw))
 @staticmethod
 def norm(v):
  n=np.linalg.norm(v);return v/n if n>0 else v
 @staticmethod
 def quality(t,score,N):
  ss=[h[2] for h in t.history[-(N-1):]]+[float(score)];return len(ss)>=N and np.mean(ss)>=.2 and max(ss)>=.3
 def duplicate(self,base,b,v,predictions,exclude_id=None):
  if not base.tracks:return False
  refs=[];vec=[]
  for t in base.tracks:
   if t.id==exclude_id:continue
   refs.append(t.box);vec.append(base.gallery[t.id][0] if t.id in base.gallery else t.vector)
   if t.confirmed and t.id in predictions:refs.append(predictions[t.id]);vec.append(base.gallery[t.id][0] if t.id in base.gallery else t.vector)
  if not refs:return False
  ov=iou_matrix(refs,[b])[:,0];cos=np.array([float(np.dot(x,v)) if x is not None and np.linalg.norm(x)>0 else -1 for x in vec]);return bool(((ov>=.7)|((ov>=.3)&(cos>=.85))).any())
 def step(self,base,d,v,predictions,used_tracks,used_dets,outputs):
  if self.mode=='off':return
  f=base.frame
  for tid,r in list(self.shadow.items()):
   t=r['track'];reason='miss_expiry' if t.last_seen!=f-1 else 'age_expiry' if f-t.history[0][0]>=15 else None
   if reason:self.log(reason,f,track_id=tid,source_kind=r['source_kind']);del self.shadow[tid]
  entries=[];self.pred={}
  for tid,r in self.shadow.items():self.pred[tid]=r['track'].filter.predict();entries.append(r)
  for t in base.tracks:
   if not t.confirmed and t.id not in used_tracks and t.last_seen==f-1:
    self.pred[t.id]=predictions[t.id];entries.append(dict(track=t,EMA=t.vector.copy(),last=t.vector.copy(),vectors=[t.vector.copy()],source_kind='adopted_high'))
  indices=[k for k in range(len(d)) if k not in used_dets and d[k,4]>=.1];matched=set();adopted=set();promoted=set()
  if entries and indices:
   ov=iou_matrix([self.pred[r['track'].id] for r in entries],d[indices,:4]);ema=np.stack([r['EMA'] for r in entries]);last=np.stack([r['last'] for r in entries]);cos=np.clip(ema@v[indices].T,-1,1);lc=np.clip(last@v[indices].T,-1,1);valid=np.linalg.norm(v[indices],axis=1)>0;allowed=(ov>=.5)&valid[None,:]
   for i,r in enumerate(entries):
    t=r['track'];wh=t.box[2:]-t.box[:2];ratios=(d[indices,2:4]-d[indices,:2])/wh;allowed[i]&=((ratios>=.67)&(ratios<=1.5)).all(1)&(np.linalg.norm(r['EMA'])>0)
    for j,k in enumerate(indices):
     # A leftover high detection is reserved only for an immediately ready promotion.
     if d[k,4]>=.6 and not self.quality(t,d[k,4],self.N):allowed[i,j]=False
     if self.duplicate(base,d[k,:4],v[k],predictions,exclude_id=t.id):allowed[i,j]=False
   safe=allowed.copy();rm=np.zeros_like(cos);cm=np.zeros_like(cos)
   for i,j in zip(*np.nonzero(allowed)):
    row=cos[i,allowed[i]&(np.arange(len(indices))!=j)];col=cos[allowed[:,j]&(np.arange(len(entries))!=i),j];rm[i,j]=cos[i,j]-row.max() if len(row) else 1.;cm[i,j]=cos[i,j]-col.max() if len(col) else 1.;safe[i,j]=cos[i,j]>=.85 and lc[i,j]>=.85 and rm[i,j]>=.05 and cm[i,j]>=.05
   reward=np.log(np.maximum(ov,1e-8)/.5)+np.log(np.maximum(cos,1e-8)/.85);pairs=assign(reward,safe)
   for i,j in pairs:
    r=entries[i];t=r['track'];k=indices[j];t.filter.update(d[k,:4]);t.box=d[k,:4].copy();t.vector=v[k].copy();t.last_seen=f;t.history.append((f,t.box.copy(),float(d[k,4])));r['EMA']=self.norm(.9*r['EMA']+.1*v[k]);r['last']=v[k].copy();r['vectors'].append(v[k].copy());used_dets.add(k);matched.add(t.id);adopted.add(t.id);self.shadow[t.id]=r
    ready=self.quality_from_history(t)
    info=dict(track_id=t.id,det_index=k,box=t.box.tolist(),score=float(d[k,4]),source_kind=r['source_kind'],observations=len(t.history),IoU=float(ov[i,j]),EMA_cosine=float(cos[i,j]),last_cosine=float(lc[i,j]),row_margin=float(rm[i,j]),column_margin=float(cm[i,j]))
    if ready:
     h=t.history[-self.N:];assert all(b[0]-a[0]==1 for a,b in zip(h[:-1],h[1:]));t.confirmed=True;t.state='tracked'
     if not any(q.id==t.id for q in base.tracks):base.tracks.append(t)
     if t.id not in base.gallery:
      scores=[x[2] for x in h];which=int(np.argmax(scores));peakframe=h[which][0];peakvector=r['vectors'][-self.N:][which];base.gallery[t.id]=(r['EMA'].copy(),peakvector.copy(),peakframe)
     used_tracks.add(t.id);outputs.append([f,t.id,*t.box,float(d[k,4])]);base.events.append(dict(frame=f,track_id=t.id,det_index=k,stage='pending_promotion',IoU=float(ov[i,j]),elapsed=1));promoted.add(t.id);self.log('promotion',f,history=[[a,b.tolist(),s] for a,b,s in h],mean_score=float(np.mean([x[2] for x in h])),peak_score=float(max(x[2] for x in h)),**info)
    else:
     t.state='pending';self.log('pending_match',f,**info)
  for tid,r in list(self.shadow.items()):
   if tid in promoted:del self.shadow[tid]
   elif tid not in matched:self.log('unmatched_drop',f,track_id=tid,source_kind=r['source_kind']);del self.shadow[tid]
 def quality_from_history(self,t):
  h=t.history[-self.N:];return len(h)==self.N and np.mean([x[2] for x in h])>=.2 and max(x[2] for x in h)>=.3
 def start(self,base,d,v,predictions,used_dets,Track):
  if self.mode not in ['low_tracklet3','low_tracklet5']:return
  for k in range(len(d)):
   if k in used_dets or not .1<=d[k,4]<.6 or np.linalg.norm(v[k])==0:continue
   if self.duplicate(base,d[k,:4],v[k],predictions):self.log('start_duplicate_veto',base.frame,det_index=k);continue
   refs=[r['track'].box for r in self.shadow.values()]
   if refs and (iou_matrix(refs,[d[k,:4]])[:,0]>=.3).any():self.log('start_shadow_veto',base.frame,det_index=k);continue
   t=Track(base.next_id,d[k,:4].copy(),KalmanFilter(d[k,:4]),base.frame,False,state='pending',history=[(base.frame,d[k,:4].copy(),float(d[k,4]))],vector=v[k].copy());base.next_id+=1;self.shadow[t.id]=dict(track=t,EMA=v[k].copy(),last=v[k].copy(),vectors=[v[k].copy()],source_kind='low_started');used_dets.add(k);self.log('low_start',base.frame,track_id=t.id,det_index=k,score=float(d[k,4]),box=d[k,:4].tolist())

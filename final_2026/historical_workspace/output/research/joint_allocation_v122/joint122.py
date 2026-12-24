"""GT-free joint confirmed-track allocation with protected lost-track takeovers."""
import numpy as np
from features import make,assign
from assignment import iou_matrix

def protect(reward,allowed,lost,source_ids,indices,baseline,margin):
 """A lost row may take an incumbent's column only with two score margins.

 The incumbent advantage and row-alternative advantage use the SAME joint
 reward matrix. Include no-match (reward0) among the alternatives. Baseline
 is planned without mutating live KF/history, so no output is undone later.
 """
 eligible=allowed.copy();allowed=allowed.copy();col={k:j for j,k in enumerate(indices)};row={tid:i for i,tid in enumerate(source_ids)}
 owner={k:tid for tid,k,stage,ov in baseline};audit=[]
 for i,tid in enumerate(source_ids):
  if not lost[i]:continue
  for k,incumbent in owner.items():
   if incumbent==tid or k not in col:continue
   j=col[k]
   if not allowed[i,j]:continue
   other=reward[i,eligible[i]&(np.arange(len(indices))!=j)]
   runner=max(0.,float(other.max())) if len(other) else 0.
   incumbent_score=float(reward[row[incumbent],j])
   row_margin=float(reward[i,j]-runner);owner_margin=float(reward[i,j]-max(0.,incumbent_score))
   accept=bool(row_margin>=margin and owner_margin>=margin and row_margin>0 and owner_margin>0)
   allowed[i,j]=accept
   audit.append(dict(source=int(tid),det=int(k),incumbent=int(incumbent),row_margin=row_margin,incumbent_margin=owner_margin,allowed=accept))
 return allowed,audit

class JointMixin:
 def joint_assign(self,predictions,d,vectors,high,low):
  self.last_baseline_plan=[];self.last_joint_debug=None
  cfg=self.config;pool=[q for q in self.tracks if q.confirmed]
  if not pool or not (high or low):return []
  def score(pp,kk,minimum,stage_name,notify=False):
   overlap=iou_matrix([predictions[q.id] for q in pp],d[kk,:4]);allowed=overlap>=minimum
   if stage_name=='joint':
    lowcols=d[kk,4]<cfg.high;gaps=np.array([self.frame-q.last_seen-1 for q in pp]);allowed[:,lowcols]&=(gaps[:,None]>=0)&(gaps[:,None]<=cfg.low_recovery_gap)
   pf,qf,cos,mask=make(pp,kk,d,vectors,predictions,self.gallery,self.frame,self.fps,overlap,allowed)
   geometry=np.log(np.maximum(overlap,1e-8)/minimum);reward=np.where(mask,np.log(np.maximum(cos,1e-8)/.8),geometry)
   dp,dq=self.scorer(pf,qf);reward[mask]+=(dp-dq[:,None])[mask]
   if notify and getattr(self,'memory_policy',None) is not None:
    reward,allowed=self.memory_policy(self,stage_name,pp,kk,overlap,predictions,d,vectors,reward.copy(),allowed.copy())
   return overlap,reward,allowed
  # Pure baseline planner: original high -> adjacent low -> short-gap low.
  used_t=set();used_d=set();baseline=[]
  for name,pp,kk,minimum in [
   ('high',pool,high,cfg.high_iou),
   ('low',[q for q in pool if q.last_seen==self.frame-1],low,cfg.low_iou),
   ('recovery',[q for q in pool if 1<=self.frame-q.last_seen-1<=cfg.low_recovery_gap],low,cfg.low_iou)]:
   pp=[q for q in pp if q.id not in used_t];kk=[k for k in kk if k not in used_d]
   if not pp or not kk:continue
   ov,r,a=score(pp,kk,minimum,name,notify=name=='high')
   for i,j in assign(r,a):
    tid=pp[i].id;k=kk[j];baseline.append((tid,k,name,float(ov[i,j])));used_t.add(tid);used_d.add(k)
  self.last_baseline_plan=baseline
  indices=high+low;minimum=np.array([cfg.high_iou if d[k,4]>=cfg.high else cfg.low_iou for k in indices])[None,:]
  ov,reward,eligible=score(pool,indices,minimum,'joint');lost=np.array([self.frame-q.last_seen-1>=1 for q in pool]);ids=[q.id for q in pool]
  allowed,takeovers=protect(reward,eligible,lost,ids,indices,baseline,self.joint_margin)
  selected=[]
  for i,j in assign(reward,allowed):
   q=pool[i];k=indices[j];name='high' if d[k,4]>=cfg.high else ('low' if q.last_seen==self.frame-1 else 'recovery')
   selected.append((q.id,k,name,float(ov[i,j])))
  before={(q,k) for q,k,_,_ in baseline};after={(q,k) for q,k,_,_ in selected};chosen=[a for a in takeovers if a['allowed'] and (a['source'],a['det']) in after]
  self.joint_logs.append(dict(frame=self.frame,confirmed_tracks=len(pool),detections=len(indices),eligible_edges=int(eligible.sum()),allowed_edges=int(allowed.sum()),baseline_matches=len(before),joint_matches=len(after),removed_pairs=len(before-after),added_pairs=len(after-before),candidate_lost_takeovers=len(takeovers),allowed_lost_takeovers=sum(a['allowed'] for a in takeovers),selected_lost_takeovers=len(chosen)))
  self.last_joint_debug=None if before==after else dict(frame=self.frame,ids=ids,indices=indices,baseline=baseline,selected=selected,reward=reward.copy(),overlap=ov.copy(),eligible=eligible.copy(),allowed=allowed.copy(),lost=lost.copy(),takeovers=takeovers,pre=[dict(id=q.id,last_seen=q.last_seen,box=q.box.copy(),state=q.state,recent=[(f,b.copy(),s) for f,b,s in q.history[-2:]]) for q in pool])
  return selected

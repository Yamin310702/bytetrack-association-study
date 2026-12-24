"""Exhaustive lost-state/episode audit and strictly offline residual labels."""
import copy,csv,io,json
from collections import Counter
from types import SimpleNamespace
import numpy as np
import common as a
from residual_tracker import Tracker,Config
from residual_features import features,target,LIMITS
from assignment import iou_matrix


def main():
 a.freeze();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());arrays={k:[] for k in ['base','history','lengths','targets','scenes','states','track_ids','frames','anchor_frames','gaps']}
 cases=[];post=[];episodes=[];inventory=[];exact={};sim_audit=[]
 for scene,info in split.items():
  gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gtframes={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)}
  truths={(int(q[0]),int(q[1])):q for q in gt if q[6]!=0 and q[7]==1 and q[4]>0 and q[5]>0};owner_cache={};count=Counter();pending=[]
  def owner(frame,box):
   key=(int(frame),*np.asarray(box).tolist())
   if key not in owner_cache:
    g=gtframes[frame];bb=g[:,2:6].copy();bb[:,2:]+=bb[:,:2];ov=iou_matrix([box],bb)[0];valid=(g[:,6]!=0)&(g[:,7]==1)&(g[:,4]>0)&(g[:,5]>0)
    good=np.flatnonzero((ov>=.5)&valid)
    if np.any((ov>=.5)&~valid):value=(None,'ignored_GT_overlap')
    elif len(good)>1:value=(None,'ambiguous_source_GT')
    elif not len(good):value=(None,'source_without_GT_support')
    else:value=(int(g[good[0],1]),'unique_source')
    owner_cache[key]=value
   return owner_cache[key]
  def source(history,last_seen,box):
   gid,reason=owner(last_seen,box)
   if gid is None:return None,reason
   known=[owner(f,b)[0] for f,b,s in history]
   if any(g is not None and g!=gid for g in known):return gid,'history_owner_conflict'
   return gid,'labelable_source'
  def append(base,hist,ll,ref,truth,state,tid,frame,anchor):
   b=np.r_[truth[2:4],truth[2:4]+truth[4:6]];y=target(ref,b)
   values=[base,hist,ll,y,scene,state,tid,frame,anchor,frame-anchor-1]
   idx=len(arrays['base'])
   for name,value in zip(arrays,values,strict=True):arrays[name].append(value)
   count[state+'_labels']+=1;count['outside_bounds_'+state]+=int(np.any(np.abs(y)>LIMITS))
   return idx
  def collect(base,hist,ll,refs,meta):
   for k,q in enumerate(meta):
    if q['state']!='lost':continue
    track=next(t for t in tracker.tracks if t.id==q['track_id']);gid,reason=source(track.history,q['last_seen'],track.box)
    truth=truths.get((q['frame'],gid));idx=-1;diagnosis='unknown_source';coverage='';visibility='';best='';eligible=''
    if reason=='labelable_source':
     if truth is None:reason='owner_GT_not_annotated_now';diagnosis='GT_not_annotated_now'
     else:
      idx=append(base[k],hist[k],ll[k],refs[k],truth,'actual',q['track_id'],q['frame'],q['last_seen'])
      box=np.r_[truth[2:4],truth[2:4]+truth[4:6]];overlap=iou_matrix([box],segment[:,:4])[0]
      supports=overlap>=.5;coverage=bool(supports.any());best=float(overlap.max()) if len(overlap) else 0.;visibility=float(truth[8])
      pred=iou_matrix([refs[k]],segment[:,:4])[0];score=segment[:,4];gap=q['frame']-q['last_seen']-1
      allowed=((score>=.6)&(pred>=.3))|((score>=.1)&(score<.6)&(pred>=.5)&(gap==1))
      eligible=bool((allowed&supports).any());diagnosis='supported_and_geometrically_eligible' if eligible else ('supported_but_geometry_or_gap_blocks' if coverage else 'no_detection_support_at_IoU_0.5')
    row=dict(sequence=scene,frame=q['frame'],original_frame=info['first_original_frame']+q['frame']-1,track_id=q['track_id'],last_seen=q['last_seen'],gap=q['frame']-q['last_seen']-1,
     source_gt=gid if gid is not None else '',label_reason=reason,sample_row=idx,visibility=visibility,detection_coverage=coverage,best_detection_GT_IoU=best,eligible_same_GT_detection=eligible,diagnosis=diagnosis)
    cases.append(row);pending.append(row);count['pre_matching_lost_states']+=1;count['label_reason_'+reason]+=1
  tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),observer=collect,fps=info['fps']);opened={};rows=[]
  cache=a.SOURCE/'cache'/(scene+'.npz');assert a.sha(cache)==json.loads(cache.with_suffix('.json').read_text())['cache_sha256']
  with np.load(cache) as z:boxes,offsets=z['boxes'],z['offsets']
  for frame,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   segment=boxes[lo:hi];pending.clear()
   for f,tid,x,y,r,b,s in tracker.update(segment):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
   live={t.id:t for t in tracker.tracks};matched={q['track_id']:q for q in tracker.events if q['stage']!='birth'}
   for q in pending:
    t=live[q['track_id']]
    if t.state=='tracked':
     now,why=owner(frame,t.box);q['match_outcome']='same_GT' if now is not None and str(now)==str(q['source_gt']) else ('different_GT' if now is not None and q['source_gt']!='' else 'unverifiable_match');q['recovery_stage']=matched[t.id]['stage']
    else:q['match_outcome']='still_lost';q['recovery_stage']=''
   for tid,ep in list(opened.items()):
    if tid not in live or live[tid].state!='lost':
     ep['end_frame']=frame;ep['lost_frames']=frame-ep['start_frame'];ep['end_reason']='expired' if tid not in live else 'reconnected'
     if tid in live:
      new,why=owner(frame,live[tid].box);ep['recovered_gt']=new if new is not None else '';ep['identity_outcome']='same_GT' if new is not None and new==ep['source_gt'] else ('different_GT' if new is not None and ep['source_gt']!='' else 'unverifiable')
     else:ep['recovered_gt']='';ep['identity_outcome']='not_reconnected'
     episodes.append(ep);del opened[tid]
   for t in tracker.tracks:
    if t.confirmed and t.state=='lost':
     gid,why=source(t.history,t.last_seen,t.box)
     post.append(dict(sequence=scene,frame=frame,original_frame=info['first_original_frame']+frame-1,track_id=t.id,last_seen=t.last_seen,missing_frames=frame-t.last_seen,source_gt=gid if gid is not None else '',source_status=why))
     if t.id not in opened:opened[t.id]=dict(sequence=scene,track_id=t.id,start_frame=frame,last_seen=t.last_seen,source_gt=gid if gid is not None else '',source_status=why)
   # Simulated missing observations: preserve the actual F1 tracker; clone only.
   if frame%5==0:
    for t in tracker.tracks:
     if not t.confirmed or t.state!='tracked' or len(t.history)<2:continue
     gid,why=source(t.history,t.last_seen,t.box)
     if why!='labelable_source':continue
     clone=copy.deepcopy(t)
     for step in range(1,min(info['fps']+1,info['validation_frames']-frame)+1):
      clone.filter.predict();future=frame+step
      if step not in a.GAPS:continue
      truth=truths.get((future,gid))
      if truth is None:continue
      bb,hh,length,refs=features([clone],future,info['fps']);idx=append(bb[0],hh[0],length[0],refs[0],truth,'simulated',t.id,future,frame)
      sim_audit.append(dict(sequence=scene,track_id=t.id,anchor_frame=frame,target_frame=future,gap=step-1,source_gt=gid,sample_row=idx,max_feature_frame=max(f for f,b,s in clone.history)))
   tracker.events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
  for ep in opened.values():ep.update(end_frame=info['validation_frames'],lost_frames=info['validation_frames']-ep['start_frame']+1,end_reason='window_end',recovered_gt='',identity_outcome='censored');episodes.append(ep)
  stream=io.StringIO(newline='');csv.writer(stream).writerows(rows);assert stream.getvalue().encode()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
  exact[scene]=True;count['frames']=info['validation_frames'];inventory.append(dict(sequence=scene,**count));print(scene,dict(count),flush=True)
 arrays={k:np.array(v) for k,v in arrays.items()};np.savez_compressed(a.OUT/'training_geometry.npz',**arrays)
 a.write(a.OUT/'all_lost_candidates.csv',cases);a.write(a.OUT/'all_post_frame_lost.csv',post);a.write(a.OUT/'all_lost_episodes.csv',episodes);a.write(a.OUT/'simulated_gap_audit.csv',sim_audit);a.write(a.OUT/'data_inventory.csv',inventory)
 assert len(cases)==sum(q['pre_matching_lost_states'] for q in inventory);assert all(q['max_feature_frame']==q['anchor_frame']<q['target_frame'] for q in sim_audit)
 a.save(a.OUT/'data_checks.json',dict(frames=sum(q['frames'] for q in inventory),all7_F1_exports_exact=exact,all_pre_matching_lost_states=len(cases),all_post_frame_lost_states=len(post),episodes=len(episodes),
  actual_labels=int((arrays['states']=='actual').sum()),simulated_labels=int((arrays['states']=='simulated').sum()),unlabelled_lost_states=sum(q['sample_row']<0 for q in cases),
  source_labels_offline_only=True,simulated_feature_max_frame_is_anchor=True,GT_absence_not_claimed_occlusion=True,training_geometry_sha256=a.sha(a.OUT/'training_geometry.npz')))
 a.verify()


if __name__=='__main__':main()

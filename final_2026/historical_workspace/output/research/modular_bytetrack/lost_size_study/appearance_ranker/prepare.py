"""Collect late-stage runtime candidate groups; unknown labels never guessed negatives."""
import csv,io,json,hashlib
from collections import Counter
import numpy as np
import common as a
from ranker_tracker import Tracker,Config
from assignment import iou_matrix


def main():
 a.freeze();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());pairs=[];labels=[];queries=[];offsets=[0];scenes=[];frames=[];positive=[];groupmeta=[];audit=[];seen={};exact={};inventories=[];candidate_rows=[]
 for scene,info in split.items():
  cache=a.SOURCE/'cache'/(scene+'.npz');fp=a.FEATURES/(scene+'.npz');md=json.loads(fp.with_suffix('.json').read_text());assert a.sha(cache)==md['cache_sha256'] and a.sha(fp)==md['feature_sha256']
  with np.load(cache) as z:boxes,detoffsets=z['boxes'],z['offsets']
  with np.load(fp) as z:vectors=z['reid'];assert np.array_equal(z['offsets'],detoffsets)
  gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gtframes={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)};truths={(int(g[0]),int(g[1])):g for g in gt if g[6]!=0 and g[7]==1 and g[4]>0 and g[5]>0};cacheowners={}
  def owner(frame,box):
   key=(int(frame),*np.asarray(box).tolist())
   if key not in cacheowners:
    g=gtframes[frame];bb=g[:,2:6].copy();bb[:,2:]+=bb[:,:2];ov=iou_matrix([box],bb)[0];valid=(g[:,6]!=0)&(g[:,7]==1)&(g[:,4]>0)&(g[:,5]>0);support=np.flatnonzero((ov>=.5)&valid)
    if ((ov>=.5)&~valid).any() or len(support)!=1:value=None
    else:value=int(g[support[0],1])
    cacheowners[key]=value
   return cacheowners[key]
  for mode in ['F1','appearance_prior']:
   count=Counter()
   def collect(pool,indices,pf,qf,allowed,cosine,frame):
    for i,t in enumerate(pool):
     count['queries_observed']+=1;cols=np.flatnonzero(allowed[i]);gid=owner(t.last_seen,t.box);historyowners=[owner(f,b) for f,b,s in t.history];reason='';label=[];group_id=''
     if gid is None:reason='unanchored_source'
     elif any(g is not None and g!=gid for g in historyowners):reason='history_owner_conflict'
     elif (frame,gid) not in truths:reason='source_GT_not_annotated_now'
     elif not len(cols):reason='empty_candidates'
     else:
      for j in cols:
       target=owner(frame,segment[indices[j],:4]);label.append(-1 if target is None else int(target==gid))
      haspos=1 in label;complete=-1 not in label
      if not haspos and not complete:reason='partial_negative_only_no_no_match_guess'
      else:
       pp=pf[i,cols].copy();qq=qf[i].copy();yy=np.array(label,np.int64);ids=np.array([lo+indices[j] for j in cols],np.int64)
       digest=hashlib.sha256(scene.encode()+np.array([frame,t.last_seen],np.int64).tobytes()+t.box.tobytes()+pp.tobytes()+qq.tobytes()+yy.tobytes()+ids.tobytes()).hexdigest()
       if digest in seen:reason='exact_duplicate_group';group_id=seen[digest]
       else:
        group_id=len(queries);seen[digest]=group_id;reason='positive_partial' if haspos and not complete else ('positive_complete' if haspos else 'verified_no_match')
        pairs.extend(pp);labels.extend(label);candidate_rows.extend(ids);queries.append(qq);offsets.append(len(pairs));scenes.append(scene);frames.append(frame);positive.append(haspos)
        groupmeta.append(dict(group_id=group_id,sequence=scene,frame=frame,original_frame=info['first_original_frame']+frame-1,track_id=t.id,source_gt=gid,rollout=mode,positive=haspos,candidates=len(cols),unknown_candidates=label.count(-1),label_type=reason,max_observation_frame=max(f for f,b,s in t.history),gallery_frame=tracker.gallery[t.id][1]))
        count['groups_retained']+=1;count['positive_groups' if haspos else 'no_match_groups']+=1;count['known_positive_pairs']+=label.count(1);count['known_negative_pairs']+=label.count(0);count['unknown_masked_pairs']+=label.count(-1)
     count[reason]+=1;audit.append(dict(sequence=scene,rollout=mode,frame=frame,track_id=t.id,source_gt=gid if gid is not None else '',candidates=len(cols),label_reason=reason,group_id=group_id))
   tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),broad_floor=.8,margin=0,observer=collect,fps=info['fps'],collect_only=mode=='F1');rows=[]
   for lo,hi in zip(detoffsets[:-1],detoffsets[1:],strict=True):
    segment=boxes[lo:hi]
    for f,tid,x,y,r,b,s in tracker.update(segment,vectors[lo:hi]):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
    tracker.events.clear();tracker.appearance_events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
   source=a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt') if mode=='F1' else a.PROBE/'results/tracking_baseline/MOT17/trackers/broad_cos080_no_margin/data'/(scene+'.txt')
   stream=io.StringIO(newline='');csv.writer(stream).writerows(rows);assert stream.getvalue().encode()==source.read_bytes();exact[scene+'/'+mode]=True;inventories.append(dict(sequence=scene,rollout=mode,**count));print(scene,mode,dict(count),flush=True)
 np.savez_compressed(a.OUT/'groups.npz',pair=np.array(pairs,np.float32),query=np.array(queries,np.float32),labels=np.array(labels,np.int64),offsets=np.array(offsets,np.int64),scenes=np.array(scenes),frames=np.array(frames,np.int64),positive=np.array(positive,bool),candidate_rows=np.array(candidate_rows,np.int64))
 assert set(positive)=={False,True};assert all(g['max_observation_frame']<g['frame'] and g['gallery_frame']<g['frame'] for g in groupmeta)
 a.write(a.OUT/'group_metadata.csv',groupmeta);a.write(a.OUT/'label_audit.csv',audit);a.write(a.OUT/'collection_inventory.csv',inventories)
 a.save(a.OUT/'data_checks.json',dict(all14_collection_exports_exact=exact,groups=len(queries),positive_groups=sum(positive),verified_no_match_groups=len(queries)-sum(positive),pair_rows=len(labels),known_positive_pairs=labels.count(1),known_negative_pairs=labels.count(0),unknown_masked_pairs=labels.count(-1),unknown_never_guessed_negative=True,all_features_past_or_current_detector_only=True,groups_sha256=a.sha(a.OUT/'groups.npz')))
 a.verify()


if __name__=='__main__':main()

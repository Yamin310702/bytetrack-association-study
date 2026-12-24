"""Passive F1 replay: frozen appearance scores, no learned gate and no GT decisions."""
import csv,io,json
from collections import Counter,defaultdict
import numpy as np
import common as a
from probe_tracker import Tracker,Config
from assignment import iou_matrix


def auc(scores,labels):
 scores=np.asarray(scores,float);labels=np.asarray(labels,int);n1=int(labels.sum());n0=len(labels)-n1
 if not n1 or not n0:return None
 order=np.argsort(scores,kind='stable');ranks=np.empty(len(scores),float);start=0
 while start<len(order):
  end=start+1
  while end<len(order) and scores[order[end]]==scores[order[start]]:end+=1
  ranks[order[start:end]]=(start+1+end)/2;start=end
 return float((ranks[labels==1].sum()-n1*(n1+1)/2)/(n1*n0))


def analyze(queries,pairs):
 primary={q['query_id']:q for q in queries if q['primary_query']};byquery=defaultdict(list)
 for p in pairs:
  if p['query_id'] in primary:byquery[p['query_id']].append(p)
 labeled=[p for p in pairs if p['query_id'] in primary and p['label'] in [0,1] and p['appearance_valid']]
 querymetrics=[];ranking=[]
 for qid,q in primary.items():
  allp=[p for p in byquery[qid] if p['appearance_valid']];eligible=[p for p in allp if p['label'] in [0,1]]
  mixed=any(p['label']==1 for p in eligible) and any(p['label']==0 for p in eligible)
  row=dict(query_id=qid,sequence=q['sequence'],frame=q['frame'],track_id=q['track_id'],source_gt=q['source_gt'],gap=q['gap'],visibility=q['visibility'],gallery_quality=q['gallery_quality'],mixed=mixed,
   positives=sum(p['label']==1 for p in eligible),negatives=sum(p['label']==0 for p in eligible),unlabeled_candidates=sum(p['label']==-1 for p in allp))
  for name,key in [('EMA','cosine_ema'),('last_high','cosine_last_high'),('IoU','IoU')]:
   if mixed:
    win=max(eligible,key=lambda p:(p[key],p['IoU'],-p['global_detection_row']));row[name+'_correct']=int(win['label']==1)
   else:row[name+'_correct']=''
   if allp:
    win=max(allp,key=lambda p:(p[key],p['IoU'],-p['global_detection_row']));row[name+'_full_winner']='same_GT' if win['label']==1 else ('other_GT' if win['label']==0 else 'unknown_candidate_GT')
   else:row[name+'_full_winner']='no_valid_candidate'
  ranking.append(row)
 scopes=[('ALL',list(primary))]+[(s,[k for k,q in primary.items() if q['sequence']==s]) for s in sorted({q['sequence'] for q in primary.values()})]
 for name,ids in scopes:
  keys=set(ids);p=[p for p in labeled if p['query_id'] in keys];rr=[r for r in ranking if r['query_id'] in keys];mixed=[r for r in rr if r['mixed']]
  r=dict(sequence=name,primary_queries=len(ids),labeled_pairs=len(p),positive_pairs=sum(q['label'] for q in p),negative_pairs=sum(q['label']==0 for q in p),mixed_queries=len(mixed))
  for method,key in [('EMA','cosine_ema'),('last_high','cosine_last_high'),('IoU','IoU')]:
   value=auc([q[key] for q in p],[q['label'] for q in p]);r[method+'_pair_AUROC']=value if value is not None else ''
   r[method+'_mixed_correct']=sum(int(q[method+'_correct']) for q in mixed);r[method+'_mixed_top1_pct']=100*r[method+'_mixed_correct']/len(mixed) if mixed else ''
  querymetrics.append(r)
 a.write(a.OUT/'query_ranking.csv',ranking);a.write(a.OUT/'separability_metrics.csv',querymetrics)
 stratified=[]
 for field in ['gallery_quality','gap_bucket','visibility_bucket']:
  groups=defaultdict(list)
  for r in ranking:
   key=r['gallery_quality'] if field=='gallery_quality' else ('1' if int(r['gap'])==1 else '2-4' if int(r['gap'])<=4 else '5-8' if int(r['gap'])<=8 else '9+' ) if field=='gap_bucket' else ('<0.3' if float(r['visibility'])<.3 else '>=0.3')
   groups[key].append(r)
  for key,rr in groups.items():
   mixed=[r for r in rr if r['mixed']];row=dict(stratum=field,group=key,queries=len(rr),mixed_queries=len(mixed))
   for method in ['EMA','last_high','IoU']:row[method+'_mixed_top1_pct']=100*sum(int(q[method+'_correct']) for q in mixed)/len(mixed) if mixed else ''
   stratified.append(row)
 a.write(a.OUT/'stratified_metrics.csv',stratified);return querymetrics[0]


def main():
 a.verify();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());cohort={(q['sequence'],int(q['frame']),int(q['track_id'])):q for q in a.read(a.LOST/'all_lost_candidates.csv')};queries=[];pairs=[];exact={};frame_rows=[]
 for scene,info in split.items():
  cache=a.SOURCE/'cache'/(scene+'.npz');feature=a.OUT/'features'/(scene+'.npz');meta=json.loads(feature.with_suffix('.json').read_text());assert a.sha(cache)==meta['cache_sha256'] and a.sha(feature)==meta['feature_sha256']
  with np.load(cache) as z:boxes,offsets=z['boxes'],z['offsets']
  with np.load(feature) as z:embeddings,valid=z['reid'],z['valid'];assert np.array_equal(z['offsets'],offsets)
  assert len(embeddings)==len(boxes)
  gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gtframes={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)};gallery={};rows=[];scenequery=0
  def observe(tracker,predictions,d):
   nonlocal scenequery
   for t in tracker.tracks:
    if not t.confirmed or t.state!='lost':continue
    key=(scene,tracker.frame,t.id);source=cohort[key];primary=int(source['sample_row'])>=0;gid=int(source['source_gt']) if source['source_gt']!='' else None;state=gallery.get(t.id)
    qid=f'{scene}:{tracker.frame}:{t.id}';ref=predictions[t.id];last=t.box[2:]-t.box[:2];center=(ref[:2]+ref[2:])/2
    centers=(d[:,:2]+d[:,2:4])/2;sizes=d[:,2:4]-d[:,:2];dist=np.linalg.norm((centers-center)/last,axis=1);ratio=sizes/last
    broad=(dist<=2)&(ratio>=.25).all(1)&(ratio<=4).all(1);overlap=iou_matrix([ref],d[:,:4])[0];gap=tracker.frame-t.last_seen-1
    strict=((d[:,4]>=.6)&(overlap>=.3))|((d[:,4]>=.1)&(d[:,4]<.6)&(overlap>=.5)&(gap==1))
    selected=np.flatnonzero(broad);scores={}
    # Compute scores solely from cached detector crops and past gallery; labels are not inputs.
    if state is not None:
     assert state['frame']<tracker.frame
     for j in selected:
      if valid[lo+j]:scores[j]=(float(state['ema']@embeddings[lo+j]),float(state['last']@embeddings[lo+j]))
    if state is None:quality='no_gallery'
    elif gid is None:quality='unknown_source'
    elif state['owners']-{gid}:quality='known_other_owner_in_gallery_history'
    elif state['unknown_updates']:quality='some_gallery_updates_unverified'
    elif state['last_owner']!=gid:quality='latest_gallery_owner_unverified'
    else:quality='all_gallery_owners_verified_same_GT'
    q=dict(query_id=qid,sequence=scene,frame=tracker.frame,original_frame=info['first_original_frame']+tracker.frame-1,track_id=t.id,source_gt=gid if gid is not None else '',primary_query=primary,
     gap=gap,visibility=source['visibility'],label_reason=source['label_reason'],gallery_quality=quality,gallery_frame=state['frame'] if state else '',gallery_source_detection_row=state['last_index'] if state else '',
     gallery_updates=state['updates'] if state else 0,broad_candidates=len(selected),valid_appearance_candidates=len(scores),positive_any_unique_detection=sum(v==gid for v in detowners) if primary else '',
     positive_broad_unique_detection=sum(detowners[j]==gid for j in selected) if primary else '',positive_strict_unique_detection=sum(v==gid and strict[j] for j,v in enumerate(detowners)) if primary else '')
    queries.append(q);scenequery+=1
    for j in selected:
     target=detowners[j];label=int(target==gid) if primary and target is not None else -1;ema,last_score=scores.get(j,('',''))
     pairs.append(dict(query_id=qid,sequence=scene,frame=tracker.frame,original_frame=q['original_frame'],track_id=t.id,source_gt=q['source_gt'],global_detection_row=int(lo+j),det_index=int(j),candidate_gt=target if target is not None else '',
      label=label,label_reason=detreasons[j] if primary else 'unlabeled_query_source',primary_query=primary,appearance_valid=j in scores,cosine_ema=ema,cosine_last_high=last_score,IoU=float(overlap[j]),
      strict_F1_eligible=bool(strict[j]),normalized_center_distance=float(dist[j]),detection_score=float(d[j,4]),gallery_frame=q['gallery_frame'],gallery_source_detection_row=q['gallery_source_detection_row']))
  tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),observer=observe)
  for frame,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   segment=boxes[lo:hi];g=gtframes[frame];bb=g[:,2:6].copy();bb[:,2:]+=bb[:,:2];overlap=iou_matrix(segment[:,:4],bb);validgt=(g[:,6]!=0)&(g[:,7]==1)&(g[:,4]>0)&(g[:,5]>0);detowners=[];detreasons=[]
   for ov in overlap:
    support=np.flatnonzero((ov>=.5)&validgt)
    if np.any((ov>=.5)&~validgt):owner,reason=None,'ignored_GT_overlap'
    elif len(support)>1:owner,reason=None,'ambiguous_GT_support'
    elif not len(support):owner,reason=None,'no_unique_GT_support'
    else:owner,reason=int(g[support[0],1]),'unique_marked_pedestrian'
    detowners.append(owner);detreasons.append(reason)
   for f,tid,x,y,r,b,s in tracker.update(segment):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
   for event in tracker.events:
    if event['stage'] not in ['birth','high','confirmation']:continue
    idx=lo+event['det_index'];assert boxes[idx,4]>=.6
    if not valid[idx]:continue
    tid=event['track_id'];v=embeddings[idx];owner=detowners[event['det_index']]
    if tid not in gallery:gallery[tid]=dict(ema=v.copy(),last=v.copy(),frame=frame,last_index=int(idx),last_owner=owner,owners={owner} if owner is not None else set(),unknown_updates=int(owner is None),updates=1)
    else:
     state=gallery[tid];new=.9*state['ema']+.1*v;norm=np.linalg.norm(new);assert norm>0;state.update(ema=new/norm,last=v.copy(),frame=frame,last_index=int(idx),last_owner=owner,updates=state['updates']+1,unknown_updates=state['unknown_updates']+int(owner is None))
     if owner is not None:state['owners'].add(owner)
   frame_rows.append(dict(sequence=scene,frame=frame,original_frame=info['first_original_frame']+frame-1,outputs=len(rows),queries_so_far=scenequery))
   tracker.events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
  stream=io.StringIO(newline='');csv.writer(stream).writerows(rows);assert stream.getvalue().encode()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes();exact[scene]=True
  print(scene,'passive replay exact; queries',scenequery,flush=True)
 a.write(a.OUT/'all_queries.csv',queries);a.write(a.OUT/'candidate_pairs.csv',pairs);a.write(a.OUT/'frame_coverage.csv',frame_rows)
 assert len(queries)==4357 and sum(q['primary_query'] for q in queries)==913 and len(frame_rows)==2652
 summary=analyze(queries,pairs);a.verify();a.c.m.verify_frozen_sources()
 a.save(a.OUT/'checks.json',dict(all7_F1_exports_exact=exact,frames=2652,all_lost_queries=4357,primary_labeled_queries=913,candidate_pairs=len(pairs),all_gallery_frames_strictly_past=True,
  gallery_high_only_updates=True,GT_only_offline_labels=True,no_head_trained=True,no_tracking_changes=True,no_identity_metric_improvement_claim=True,summary=summary))
 print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

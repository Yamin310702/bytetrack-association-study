import common as c
import json,gzip,collections,math
import numpy as np
from labels import owner
from align import iou

def main():
 p=c.verify();assert (c.OUT/'replays_complete.json').exists();allrows=[];details=[];hard=[]
 for inp in p['inputs']:
  scene=inp['sequence'];z=np.load(inp['cache']);boxes=z['boxes'];offsets=z['offsets'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);by={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};queries=json.loads((c.OUT/'aligned'/f'{scene}.json').read_text());snap={}
  for m in p['methods']:
   path=c.OUT/'snapshots'/scene/f'{m["name"]}.json.gz';check=json.loads(path.with_suffix('.check.json').read_text());assert check['observer_numeric_outputs_byte_exact'] and c.sha(path)==check['snapshot_sha256']
   with gzip.open(path,'rt') as h:
    for s in json.load(h):snap[m['name'],s['frame']]=s
  for q0 in queries:
   q=dict(q0);q['coarse_category']=q['category'];q['hard_training_eligible']=False;q['decision_detail']='';detail=dict(query=q.copy())
   if q['category']=='needs_stage_diagnosis':
    s=snap[q['method'],q['return_frame']];tid=q['anchor_track'];pre=next((a for a in s['pre_sources'] if a['id']==tid),None);assert pre is not None and pre['last_seen']==q['source_last_seen'] and pre['confirmed'];f=q['return_frame'];d=boxes[offsets[f-1]:offsets[f]];target=set(q['clean_target_boxes']);ss=[a for a in s['stages'] if a['source_track']==tid];chosen=next((e for e in s['events'] if e['track_id']==tid and e['stage']!='birth'),None);selected_owner=owner(d[chosen['det_index'],:4],by[f]) if chosen else None
    # Recompute predicted-box IoU even when invalid descriptor entries have zero model features.
    ov=iou([pre['predicted_box']],d[:,:4])[0];eligible=[];model_edges=[];stage_rows=[]
    for a in ss:
     minimum=.3 if a['stage']=='high' else .5
     for j,k in enumerate(a['indices']):
      assert bool(ov[k]>=minimum)==a['allowed'][j]
      if k in target and a['allowed'][j]:
       edge=dict(stage=a['stage'],det_index=k,model_mask=a['model_mask'][j],prior=a['prior'][j],reward=a['reward'][j] if a['reward'] is not None else None);eligible.append(edge)
       if a['model_mask'][j]:model_edges.append(edge)
     stage_rows.append(a)
    q['selected_det']=chosen['det_index'] if chosen else None;q['selected_stage']=chosen['stage'] if chosen else None;q['selected_GT_owner']=selected_owner;q['clean_target_eligible_edges']=len(eligible);q['MLP_target_eligible_edges']=len(model_edges);q['max_target_predicted_IoU']=max(float(ov[k]) for k in target);q['max_eligible_target_reward']=max((a['reward'] for a in eligible if a['reward'] is not None),default=None);q['max_target_appearance_prior']=max((a['prior'] for a in eligible),default=None)
    if chosen:
     q['category']='source_selected_other_GT' if selected_owner is not None and selected_owner!=q['GT'] else 'source_selected_ambiguous_detection'
     if eligible and q['arm']=='Learned':
      a=next(x for x in ss if x['stage']==chosen['stage']);scores=[(float(a['reward'][j]),k) for j,k in enumerate(a['indices']) if a['allowed'][j]];best=max(scores,default=(0,None));q['decision_detail']='row_score_prefers_non_target' if best[1] not in target else 'joint_assignment_competition'
     elif not eligible:q['decision_detail']='correct_box_not_eligible_in_source_stages'
    elif not eligible:
     lowonly=all(d[k,4]<.6 for k in target)
     consumed=[e for e in s['events'] if e['det_index'] in target and e['track_id']!=tid]
     if lowonly and q['source_missing']>4:q['category']='low_score_gap_scope_excludes_source'
     elif lowonly and consumed and all(e['stage'] in ['low','high'] for e in consumed):q['category']='target_consumed_before_recovery'
     else:q['category']='motion_IoU_gate_excludes_target'
    elif q['arm']=='Learned' and not model_edges:q['category']='appearance_features_unavailable'
    elif q['arm']=='Learned' and q['max_eligible_target_reward']<=0:
     q['category']='nonpositive_target_reward';q['decision_detail']='neural_residual_veto' if q['max_target_appearance_prior']>0 else 'appearance_plus_residual_nonpositive'
    else:q['category']='joint_assignment_competition'
    # Export only failures with feature-valid correct candidates and strict causal source anchor.
    first=None
    for a,b in zip(pre['history'][:-1],pre['history'][1:]):
     if b['frame']!=a['frame']+1:continue
     ga=owner(a['box'],by.get(a['frame'],np.empty((0,9))));gb=owner(b['box'],by.get(b['frame'],np.empty((0,9))))
     if ga is not None and ga==gb:first=ga;break
    q['first_clean_source_anchor_GT']=first
    if q['arm']=='Learned' and first==q['GT']:
     for a in ss:
      jj=[j for j,k in enumerate(a['indices']) if a['model_mask'][j]]
      if not any(a['indices'][j] in target for j in jj):continue
      inds=[a['indices'][j] for j in jj];owners=[owner(d[k,:4],by[f]) for k in inds];labels=[-1 if g is None else int(g==q['GT']) for g in owners];selected_here=chosen is not None and chosen['stage']==a['stage'];selected_label=labels[inds.index(chosen['det_index'])] if selected_here and chosen['det_index'] in inds else None
      # Unknown selected crops cannot be converted into hard negatives.
      clean_failure=(selected_here and selected_label==0) or (chosen is None and all(g is not None for g in owners))
      if not clean_failure:continue
      q['hard_training_eligible']=True;hard.append(dict(event_id=q['event_id'],method=q['method'],seed=q['seed'],sequence=scene,frame=f,source_track=tid,source_GT=q['GT'],stage=a['stage'],missing=q['source_missing'],category=q['category'],indices=inds,owners=owners,labels=labels,pair=[a['pair_features'][j] for j in jj],query=a['query_features'],prior=[a['prior'][j] for j in jj],reward=[a['reward'][j] for j in jj],selected_label=selected_label,first_anchor_GT=first))
    detail.update(pre_source=pre,stages=stage_rows,events=s['events'],eligible_target_edges=eligible,predicted_IoUs=ov.tolist(),current_target_boxes=[d[k].tolist() for k in target]);details.append(dict(detail,query=q.copy()))
   allrows.append(q)
 c.save(c.OUT/'diagnosed_events.json',allrows);c.save(c.OUT/'case_details.json',details);c.save(c.OUT/'hard_queries.json',hard)
 fields=['event_id','sequence','method','seed','GT','anchor_frame','return_frame','gap','gap_seconds','source_missing','return_status','same_ID_within5','anchor_clean','source_pre_identity_clean','GT_return_detection_covered','category','decision_detail','hard_training_eligible']
 c.write(c.OUT/'events.csv',[{k:q.get(k) for k in fields} for q in allrows]);means=[]
 for m in p['methods']:
  rr=[q for q in allrows if q['method']==m['name']];known=[q for q in rr if q['anchor_track'] is not None and q['anchor_clean']];same=[q for q in known if q['return_status']=='same_ID'];means.append(dict(method=m['name'],events=len(rr),anchor_GTownership_pass=len(known),same_ID_first_return=len(same),same_ID_first_return_pct=100*len(same)/len(known) if known else 0,same_ID_within5=sum(q['same_ID_within5'] for q in known),no_cached_box_all_GT_events=sum(not q['GT_return_detection_covered'] for q in rr),source_missing_before_return=sum(q['source_missing'] is not None and q['source_missing']>=1 for q in known),continuous_observation_sameID=sum(q['source_missing']==0 for q in same),recovered_after_actual_gap_sameID=sum(q['source_missing'] is not None and q['source_missing']>=1 for q in same),strict_hard_query_contexts=sum(h['method']==m['name'] for h in hard)))
 c.write(c.OUT/'method_summary.csv',means);cats=[];buckets=[]
 for m in p['methods']:
  rr=[q for q in allrows if q['method']==m['name']]
  for category,n in collections.Counter(q['category'] for q in rr).items():cats.append(dict(method=m['name'],category=category,count=n))
  for bucket in ['1','2-4','5-14','15-30','31+']:
   def key(q):return '1' if q['gap']==1 else '2-4' if q['gap']<=4 else '5-14' if q['gap']<=14 else '15-30' if q['gap']<=30 else '31+'
   bb=[q for q in rr if key(q)==bucket];known=[q for q in bb if q['anchor_track'] is not None and q['anchor_clean']];buckets.append(dict(method=m['name'],GT_lowvis_gap_frames=bucket,all_events=len(bb),reliable_anchors=len(known),same_ID=sum(q['return_status']=='same_ID' for q in known),within5=sum(q['same_ID_within5'] for q in known)))
 c.write(c.OUT/'categories.csv',cats);c.write(c.OUT/'gap_buckets.csv',buckets);c.save(c.OUT/'summary.json',dict(GT_return_events=121,method_event_records=len(allrows),methods=4,all_intervals_continuous_GT_low_visibility=True,hard_query_contexts=len(hard),hard_unique_events=len({h['event_id'] for h in hard}),training=False,GT_proxy_not_proven_physical_occlusion=True,official_tracking_metrics=False));print('DIAGNOSED',len(allrows),'records',len(hard),'strict trainable hard-query contexts',flush=True)
if __name__=='__main__':main()

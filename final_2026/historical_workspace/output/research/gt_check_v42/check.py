"""Independent scalar-Python GT audit; does not import collector's label function."""
from pathlib import Path
import csv,json,math,hashlib,collections
HERE=Path(__file__).resolve().parent;R=HERE/'results';PREV=HERE.parent/'additional_rivals_v41/results'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
plan=json.loads((PREV/'plan.json').read_text());records=json.loads((PREV/'all_review_records.json').read_text());assert len(records)==285;inputs={i['sequence']:i for i in plan['inputs']};by={}
for scene,info in inputs.items():
 assert sha(info['GT'])==info['GT_sha256'];frames=collections.defaultdict(list)
 with Path(info['GT']).open() as h:
  for row in csv.reader(h):
   a=list(map(float,row));f=int(a[0]);frames[f].append(dict(frame=f,id=int(a[1]),box=[a[2],a[3],a[2]+a[4],a[3]+a[5]],valid=a[6]!=0 and a[7]==1,mark=a[6],class_id=int(a[7]),visibility=a[8] if len(a)>8 else None))
 by[scene]=frames

def audit(box,rows):
 x,y,x2,y2=map(float,box);area=max(0,x2-x)*max(0,y2-y);assert area>0;over=[]
 for g in rows:
  u,v,u2,v2=g['box'];inter=max(0,min(x2,u2)-max(x,u))*max(0,min(y2,v2)-max(y,v));ga=max(0,u2-u)*max(0,v2-v);union=area+ga-inter;ov=inter/union if union>0 else 0.;cx=(u+u2)/2;cy=(v+v2)/2;over.append(dict(GT=g['id'],IoU=ov,fraction_detection=inter/area,centre_inside=x<cx<x2 and y<cy<y2,valid=g['valid'],box=g['box'],visibility=g['visibility']))
 good=[g for g in over if g['valid'] and g['IoU']>=.5];ignored=[g for g in over if not g['valid'] and g['IoU']>=.5];raw=good[0]['GT'] if len(good)==1 else None;mixed=[g['GT'] for g in over if g['valid'] and g['GT']!=raw and g['centre_inside'] and g['fraction_detection']>=.2]
 if not good:reason='no_valid_GT_at_IoU_0.5'
 elif len(good)>1:reason='multiple_valid_GT_at_IoU_0.5'
 elif ignored:reason='ignored_GT_overlap'
 elif mixed:reason='mixed_person_crop'
 else:reason='unique_clean_owner'
 valid=sorted((g for g in over if g['valid']),key=lambda g:g['IoU'],reverse=True);return dict(owner=raw if reason=='unique_clean_owner' else None,raw_unique_owner=raw,reason=reason,best_GT=valid[0]['GT'] if valid else None,best_IoU=valid[0]['IoU'] if valid else 0.,mixed_GT=mixed,other_person_fraction=max((g['fraction_detection'] for g in over if g['valid'] and g['GT']!=raw),default=0.),overlaps=[g for g in over if g['IoU']>0 or g['GT']==raw])

queries=[];candidates=[];sources=[];mismatches=[];reason_counts=collections.Counter();source_fail=collections.Counter()
for r in records:
 scene=r['sequence'];frame=r['frame'];assert inputs[scene]['collection_start_original']<=frame<=inputs[scene]['info']['validation_frames'];rows=by[scene][frame];aa=[audit(b,rows) for b in r['candidate_boxes']];sg=[]
 for role,ff,bb in [('anchor',r['anchor_frames'],r['anchor_boxes']),('recent',r['recent_frames'],r['recent_boxes']),('gallery',[r['gallery_frame']],[r['gallery_box']])]:
  for f,b in zip(ff,bb):
   assert f<frame;g=audit(b,by[scene][f]);sg.append(dict(role=role,frame=f,box=b,**g));sources.append(dict(query_id=r['query_id'],sequence=scene,query_frame=frame,role=role,observation_frame=f,expected_source_GT=r['source_GT'],GT_owner=g['owner'],reason=g['reason'],best_GT=g['best_GT'],best_IoU=g['best_IoU']))
 anchor_ok=r['source_GT'] is not None and len(r['anchor_frames'])==2 and r['anchor_frames'][1]==r['anchor_frames'][0]+1 and all(g['owner']==r['source_GT'] for g in sg if g['role']=='anchor');recent_ok=len(r['recent_frames'])==2 and all(g['owner']==r['source_GT'] for g in sg if g['role']=='recent');gallery_ok=all(g['owner']==r['source_GT'] for g in sg if g['role']=='gallery');present=sum(g['valid'] and g['id']==r['source_GT'] for g in rows)==1;source_ok=anchor_ok and recent_ok and gallery_ok and present
 expected=[-1 if not source_ok or a['owner'] is None else int(a['owner']==r['source_GT']) for a in aa];owners=[a['owner'] for a in aa];same=expected.count(1);different=expected.count(0)
 if owners!=r['candidate_owners'] or expected!=r['labels']:mismatches.append(dict(query_id=r['query_id'],stored_owners=r['candidate_owners'],GT_owners=owners,stored_labels=r['labels'],GT_labels=expected))
 if not source_ok:source_fail[r.get('source_failure') or 'unconfirmed_source']+=1
 for j,a in enumerate(aa):
  reason_counts[a['reason']]+=1;candidates.append(dict(query_id=r['query_id'],kind=r['kind'],sequence=scene,frame=frame,stage=r['stage'],source_GT=r['source_GT'],candidate=f'C{j}',stored_label=r['labels'][j],GT_derived_label=expected[j],GT_owner=a['owner'],raw_unique_owner=a['raw_unique_owner'],GT_reason=a['reason'],best_GT=a['best_GT'],best_IoU=a['best_IoU'],IoU_with_source_GT=next((x['IoU'] for x in a['overlaps'] if x['GT']==r['source_GT'] and x['valid']),0.),other_person_fraction=a['other_person_fraction'],label_agrees=expected[j]==r['labels'][j]))
 relevant={g['id']:g for g in rows if g['id']==r['source_GT']}
 for a in aa:
  for ov in a['overlaps']:
   if ov['fraction_detection']>=.05 or ov['IoU']>=.05:relevant[ov['GT']]=next(g for g in rows if g['id']==ov['GT'])
 prevf=r['recent_frames'][-1];prevbox=r['recent_boxes'][-1];pa=audit(prevbox,by[scene][prevf]);prevgt=[g for g in by[scene][prevf] if g['id']==r['source_GT'] or any(x['GT']==g['id'] and (x['fraction_detection']>=.05 or x['IoU']>=.05) for x in pa['overlaps'])]
 event=f'{scene}:{frame}:{r["source_GT"]}:{r["stage"]}';queries.append(dict(r,GT_check=dict(source_confirmed=source_ok,anchor_ok=anchor_ok,recent_ok=recent_ok,gallery_ok=gallery_ok,current_source_present=present,GT_labels=expected,candidates=aa,source_observations=sg,labels_agree=expected==r['labels'],owners_agree=owners==r['candidate_owners'],same_candidates=same,different_candidates=different,strict_rival_confirmed=source_ok and same>0 and different>0,event_id=event),current_GT_boxes=list(relevant.values()),previous_GT_boxes=prevgt))
assert not mismatches,mismatches
write(R/'candidate_GT_checks.csv',candidates);write(R/'source_GT_checks.csv',sources);save(R/'checked_records.json',queries);save(R/'mismatches.json',mismatches)
auto=[r for r in queries if r['kind']=='auto'];review=[r for r in queries if r['kind']=='review_only'];assert all(r['GT_check']['strict_rival_confirmed'] for r in auto);assert all(not r['GT_check']['strict_rival_confirmed'] for r in review);auto_events={r['GT_check']['event_id'] for r in auto};summary=dict(total_records=len(queries),auto_records=len(auto),auto_unique_events=len(auto_events),auto_same_different_labels_all_agree=True,review_only_records=len(review),review_only_promoted=0,label_mismatches=0,owner_mismatches=0,candidate_entries=len(candidates),source_observation_entries=len(sources),candidate_reason_counts=dict(reason_counts),source_unconfirmed_queries=sum(not r['GT_check']['source_confirmed'] for r in queries),source_failure_reasons=dict(source_fail),unchanged_unknown_entries=sum(x['GT_derived_label']==-1 for x in candidates),label_overrides=0,independent_scalar_GT_implementation=True,training=False,independent_test=False)
save(R/'summary.json',summary);save(R/'source_manifest.json',dict(inputs={str(PREV/n):sha(PREV/n) for n in ['plan.json','all_review_records.json','verification.json']},GT={i['GT']:i['GT_sha256'] for i in plan['inputs']},code_sha256=sha(__file__)));print('INDEPENDENT_GT_CHECK_PASS',json.dumps(summary),flush=True)

"""Training-only feasibility audit of recorded real handoffs, no new tracking policy."""
from pathlib import Path
import sys,json,pickle,gzip,csv,collections,bisect,hashlib,numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'memory_spacing_v119'));import common119 as c
def sha(f):return c.sha(f)
def save(name,x):c.save(OUT/name,x)
def iou(boxes,gtbox):
 wh=np.maximum(np.minimum(boxes[:,2:4],gtbox[2:])-np.maximum(boxes[:,:2],gtbox[:2]),0);it=wh.prod(1);ar=np.maximum(boxes[:,2:4]-boxes[:,:2],0).prod(1);ga=np.maximum(gtbox[2:]-gtbox[:2],0).prod();return np.divide(it,ar+ga-it,out=np.zeros_like(it),where=ar+ga-it>0)
assert not(OUT/'mechanism_audit_complete.json').exists();p=c.verify();m=ROOT/'expanded_handoffs_v100/results';evidence=json.loads((m/'real_handoff_evidence.json').read_text());v95plan=json.loads((ROOT/'learned_relink_v95/results/data_plan.json').read_text());v115plan=json.loads((ROOT/'trainable_diverse_memory_v115/results/plan.json').read_text());paths=[m/'examples.pkl',m/'real_handoff_evidence.json',m/'tracking/mining/CLEAR_matches.csv',ROOT/'learned_relink_v95/results/data_plan.json',ROOT/'trainable_diverse_memory_v115/results/plan.json']+[m/'mining_traces'/f'{s}.pkl.gz' for s in sorted({r['sequence'] for r in evidence})]
save('mechanism_audit_plan.json',dict(scope='Read-only TRAINmechanismdiagnosticon existing25realforeignrecords/7eventkeys and15054retainedfeature rows. No native rerun,no parameter choice,no newGTpolicydeployed. Conservative existingownerlabels;unknownstaysunknown. Recordedstagecandidatesonly,notclaimaboutallunrecordedstages.',sources=[dict(path=str(f),sha256=sha(f)) for f in paths],code_sha256=sha(H/'mechanism_audit120.py'),protected_scenes_excluded=['dancetrack0016','dancetrack0020','dancetrack0008','dancetrack0012','dancetrack0015']))
rows=pickle.load((m/'examples.pkl').open('rb'))['rows'];wrong=[r for r in rows if r['teacher_wrong_selected']];row_summary=dict(retained_rows=len(rows),known_positive_pairs=sum(int((r['labels']==1).sum()) for r in rows),known_negative_pairs=sum(int((r['labels']==0).sum()) for r in rows),unknown_pairs=sum(int((r['labels']<0).sum()) for r in rows),executed_wrong_feature_rows=len(wrong),executed_wrong_rows_with_known_correct_allowed_candidate=sum(bool((r['labels']==1).any()) for r in wrong),executed_wrong_rows_without_known_correct_allowed_candidate=sum(not (r['labels']==1).any() for r in wrong),feature_rows_not_independent_events=True)
native=collections.defaultdict(list)
for r in csv.DictReader((m/'tracking/mining/CLEAR_matches.csv').open()):native[r['sequence'],r['variant'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
for v in native.values():v.sort()
owner=c.module('owner120',ROOT/'recovery_failure_audit_v43/labels.py').owner;out=[]
for seq in sorted({r['sequence'] for r in evidence}):
 spec=next(r for r in v95plan['cache'] if r['scene']==seq);assert sha(spec['path'])==spec['sha256']
 with np.load(spec['path']) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
 gp=next(r for r in v115plan['GT'] if r['scene']==seq);assert sha(gp['path'])==gp['sha256'];gg=np.loadtxt(gp['path'],delimiter=',',ndmin=2);gt={f:gg[gg[:,0]==f] for f in range(1,int(gg[:,0].max())+1)};targets={r['frame'] for r in evidence if r['sequence']==seq};frames={}
 with gzip.open(m/'mining_traces'/f'{seq}.pkl.gz','rb') as h:
  while True:
   try:r=pickle.load(h)
   except EOFError:break
   if r['frame'] in targets:frames[r['frame']]=r
 memo={}
 def own(f,k):
  if (f,k) not in memo:
   g=owner(dd[off[f-1]+k,:4],gt.get(f,np.empty((0,9))));memo[f,k]=-1 if g is None else int(g)
  return memo[f,k]
 for e in [x for x in evidence if x['sequence']==seq]:
  f=e['frame'];gen=e['generator'];stage=e['stage'];source=e['source'];k=e['det_index'];d=dd[off[f-1]:off[f]];assert np.array_equal(d[k,:5],np.asarray(e['current_detection'],np.float32));assert own(f,k)==e['current_GT'];groups=[g for g in frames[f]['generators'][gen] if g['stage']==stage];matching=[(g,r) for g in groups for r in g['rows'] if r['source']==source and r['executed_selected']==k];assert len(matching)==1,(seq,f,gen,source);group,sr=matching[0];correct_local=[j for j in sr['det_indices'] if own(f,j)==e['memory_GT']];global_clean=[j for j in range(len(d)) if own(f,j)==e['memory_GT']];gr=gt.get(f,np.empty((0,9)));source_gt=gr[(gr[:,1]==e['memory_GT'])&(gr[:,6]!=0)&(gr[:,7]==1)];cover=[]
  if len(source_gt):
   b=source_gt[0,2:6].copy();b[2:]+=b[:2];cover=np.flatnonzero(iou(d,b)>=.5).tolist()
  source_status='source_GT_absent_or_ignored' if not len(source_gt) else 'clean_source_detection_outside_allowed_row' if global_clean and not correct_local else 'clean_source_detection_inside_allowed_row' if correct_local else 'only_ambiguous_coverage_for_source_GT' if cover else 'no_useful_cached_detection_for_source_GT'
  history=native[seq,gen,e['current_GT']];past=[(ff,tid) for ff,tid in history if ff<f];prior=past[-1][1] if past else None;assert bool(past)==e['target_had_prior_native_match'];assert prior==e['prior_target_native_ID'];priorrows=[r for r in group['rows'] if r['source']==prior] if prior is not None else [];clean_owners=[]
  for row in group['rows']:
   refs=row['high_refs'];who=[own(ff,j) for ff,j in refs];target=e['current_GT'];anchor=[x for x in native[seq,gen,target] if refs and x[0]<=refs[-1][0]]
   if len(who)==2 and who==[target,target] and anchor and anchor[-1][1]==row['source']:clean_owners.append(dict(source=row['source'],is_last_native_prior=row['source']==prior,wrong_box_is_allowed=k in row['det_indices'],already_executed_detection=row['executed_selected']))
  route='new_target_first_native_observation' if prior is None else 'last_target_ID_already_equals_foreign_source' if prior==source else 'last_target_ID_clean_and_can_take_box' if any(z['source']==prior and z['wrong_box_is_allowed'] for z in clean_owners) else 'last_target_ID_present_but_no_verified_clean_allowed_redirect' if priorrows else 'last_target_ID_not_in_recorded_stage_rows'
  out.append(dict(scene=seq,frame=f,stage=stage,generator=gen,foreign_source=source,source_GT=e['memory_GT'],current_GT=e['current_GT'],det_index=k,current_score=float(d[k,4]),base_reward=e['base_reward'],source_person_detection_status=source_status,source_known_correct_allowed_detections=correct_local,source_global_clean_detections=global_clean,source_global_iou_coverage=cover,target_last_native_ID=prior,target_route=route,clean_target_owner_candidates=clean_owners,current_native_switch=e['current_native_switch']))
key=lambda r:(r['scene'],r['frame'],r['source_GT'],r['current_GT'],r['det_index']);unique={key(r) for r in out};summary=dict(**row_summary,foreign_records=len(out),unique_foreign_event_keys=len(unique),source_detection_status_records=dict(collections.Counter(r['source_person_detection_status'] for r in out)),target_route_records=dict(collections.Counter(r['target_route'] for r in out)),records_with_legal_clean_lastID_redirect=sum(r['target_route']=='last_target_ID_clean_and_can_take_box' for r in out),unique_keys_with_any_legal_clean_lastID_redirect=len({key(r) for r in out if r['target_route']=='last_target_ID_clean_and_can_take_box'}),current_switch_records=sum(r['current_native_switch'] for r in out),no_policy_deployed=True,no_tuning=True)
save('training_handoff_mechanisms.json',out);save('mechanism_summary.json',summary);save('mechanism_audit_complete.json',dict(source_hashes_unchanged=all(sha(r['path'])==r['sha256'] for r in json.loads((OUT/'mechanism_audit_plan.json').read_text())['sources']),records=len(out),unique_event_keys=len(unique),no_new_tracking_training_or_parameter_selection=True));print(json.dumps(summary,indent=2))

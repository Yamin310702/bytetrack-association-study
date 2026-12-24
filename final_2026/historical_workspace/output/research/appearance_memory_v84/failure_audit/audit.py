"""Offline diagnostic replay of V82 only. No training/settings changes."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import bootstrap84 as c
import numpy as np,torch,csv,json,collections
from tracker84 import Tracker
from fusion import load,scorer
from memory84 import observe,candidate_group
from assignment import iou_matrix
read=lambda p:list(csv.DictReader(p.open()))
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 eps=[r for r in read(c.OUT/'occlusion_episodes.csv') if r['method']=='V82' and r['old_ID'] and r['safe_same']=='False'];assert len(eps)==35
 parent=c.b.c.verify();m,_=load(c.b.verify()['models'][0]['path']);fn=scorer(m);owner=c.module('audit84_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 motion=[r for r in read(c.b.OUT/'motion_corrections.csv') if r['arm']=='joint_motion'];motionby=collections.defaultdict(list)
 for r in motion:motionby[r['sequence'],int(r['frame'])].append(r)
 checks=[];frames=[];edges=[];banks=[];histories=[]
 for inp in parent['full_inputs']:
  seq=inp['sequence'];spec=next(s for s in p['inputs'] if s['scene']==seq);assert c.sha(spec['path'])==spec['sha256'];z=np.load(spec['path']);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['info']['validation_frames']+1)};episodes=[e for e in eps if e['scene']==seq];t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');replayed=[];stagecache=[]
  def hook(tt,stage,pool,indices,overlap,pred,d,v,reward,allowed):
   for e in episodes:
    if not int(e['return_frame'])<=tt.frame<=int(e['return_frame'])+4:continue
    old=int(e['old_ID']);q=next((q for q in pool if q.id==old),None)
    if q is None:continue
    gid=int(e['GT']);target=gg[tt.frame];target=target[(target[:,1]==gid)&(target[:,6]!=0)&(target[:,7]==1)]
    if not len(target):continue
    box=target[0,2:6].copy();box[2:]+=box[:2];ov=iou_matrix([box],d[indices,:4])[0];i=next(i for i,q0 in enumerate(pool) if q0.id==old)
    group=candidate_group(tt,q,indices,d,v,pred)
    mem=getattr(tt,'appearance_bank',{}).get(old,[])
    if mem:
     bankowners=[owner(x['box'],gg[x['frame']]) for x in mem];banks.append(dict(episode=e['episode'],frame=tt.frame,stage=stage,slots=len(mem),known_wrong_slots=sum(o is not None and o!=gid for o in bankowners),unknown_slots=sum(o is None for o in bankowners),low_visibility_slots=sum(any(r[1]==gid and r[8]<.5 for r in gg[x['frame']]) for x in mem),slot_frames=';'.join(str(x['frame']) for x in mem)))
    for j,k in enumerate(indices):
     if ov[j]<.5:continue
     good=owner(d[k,:4],gg[tt.frame]);gallery=t.gallery.get(old);cos=float(gallery[0]@v[k]) if gallery is not None else None
     stagecache.append(dict(episode=e['episode'],scene=seq,frame=tt.frame,GT=gid,old_ID=old,stage=stage,det_index=k,GT_IoU=float(ov[j]),unique_owner=good,source_last_seen=q.last_seen,missing_gap=tt.frame-q.last_seen-1,prediction_IoU=float(overlap[i,j]),allowed=bool(allowed[i,j]),reward=float(reward[i,j]),det_score=float(d[k,4]),EMA_cosine=cos,memory_ready=len(mem)>=2,memory_slots=len(mem),memory_top8_includes=(k in group['indices']) if group else False,pred_box=';'.join(map(str,pred[old]))))
   return reward,allowed
  t.memory_policy=hook
  for f in range(1,inp['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];centres={};expected=[q for q in t.tracks if q.confirmed and q.state=='lost' and 1<=f-q.last_seen-1<=4];mr=motionby[seq,f];assert {q.id for q in expected}=={int(r['track_id']) for r in mr},(seq,f,'motion query mismatch')
   for r in mr:
    q=next(q for q in expected if q.id==int(r['track_id']));assert q.last_seen==int(r['last_seen']);b=np.asarray(q.box,np.float32);dis=np.asarray([float(r['neural_dx_WH']),float(r['neural_dy_WH'])],np.float32);neural=(b[:2]+b[2:])/2+dis*(b[2:]-b[:2]);kf=(q.filter.F@q.filter.x)[:2];centres[q.id]=.75*kf+.25*neural
   before={q.id:dict(confirmed=q.confirmed,last_seen=q.last_seen,state=q.state) for q in t.tracks};stagecache=[];out=t.update(d,v,centres);assigned={e['det_index']:e['track_id'] for e in t.events if e['frame']==f and e['stage']!='birth'};events={e['track_id']:e for e in t.events if e['frame']==f and e['stage']!='birth'}
   for r in stagecache:
    who=assigned.get(r['det_index']);ev=events.get(r['old_ID']);r.update(assigned_track=who,old_assigned_det=ev['det_index'] if ev else None,old_assigned_stage=ev['stage'] if ev else None);edges.append(r)
   for e in episodes:
    if not int(e['return_frame'])<=f<=int(e['return_frame'])+4:continue
    gid=int(e['GT']);old=int(e['old_ID']);target=gg[f];target=target[(target[:,1]==gid)&(target[:,6]!=0)&(target[:,7]==1)][0];box=target[2:6].copy();box[2:]+=box[:2];ov=iou_matrix([box],d[:,:4])[0] if len(d) else np.array([]);idx=np.flatnonzero(ov>=.5).tolist();unique=[k for k in idx if owner(d[k,:4],gg[f])==gid];state=before.get(old);alive=any(q.id==old for q in t.tracks);source=next((q for q in t.tracks if q.id==old),None);ev=events.get(old);frames.append(dict(episode=e['episode'],scene=seq,frame=f,GT=gid,old_ID=old,IoU_covered_detections=len(idx),unique_correct_detections=len(unique),high_correct=sum(d[k,4]>=t.config.high for k in unique),low_correct=sum(d[k,4]<t.config.high for k in unique),source_present_before=state is not None,source_alive_after=alive,source_last_seen_before=state['last_seen'] if state else None,missing_gap_before=f-state['last_seen']-1 if state else None,source_updated=ev is not None,source_update_owner=owner(d[ev['det_index'],:4],gg[f]) if ev else None,source_update_stage=ev['stage'] if ev else None,unique_det_indices=';'.join(map(str,unique)),GT_visibility=float(target[8])))
   observe(t,d,v)
   if f>=p['boundaries'][seq]+1:replayed.extend([[ff-p['boundaries'][seq],tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out])
   t.events=[]
  ref=np.loadtxt(c.OUT/'tracking/validation/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);aa=np.asarray(replayed);assert aa.shape==ref.shape and aa.tobytes()==ref.tobytes();checks.append(dict(scene=seq,V82_archive_byte_exact=True,neural_motion_from_archived_float32_displacements=True));print('AUDIT EXACT',seq,flush=True)
 # Exclusive operational categories, deepest available correct-candidate opportunity in the five-frame return window.
 classified=[]
 for e in eps:
  ff=[r for r in frames if r['episode']==e['episode']];ee=[r for r in edges if r['episode']==e['episode'] and r['unique_owner']==int(e['GT'])];allowed=[r for r in ee if r['allowed']];unique=sum(r['unique_correct_detections'] for r in ff);covered=sum(r['IoU_covered_detections'] for r in ff);late=any(r['source_update_owner']==int(e['GT']) for r in ff);positive=[r for r in allowed if r['reward']>0]
  if e['old_ID_handoff']=='True':category='old_ID_handoff'
  elif not covered:category='no_cached_detection'
  elif not unique:category='ambiguous_detection_ownership'
  elif late:category='old_ID_returned_after_first_new_ID'
  elif allowed:category='assignment_competition' if positive else 'learned_no_match_reward'
  elif ee:category='IoU_gate_rejection'
  elif not any(r['source_alive_after'] for r in ff if r['unique_correct_detections']):category='lifecycle_expired'
  else:category='stage_or_gap_ineligible'
  bb=[r for r in banks if r['episode']==e['episode']];classified.append(dict(episode=e['episode'],scene=e['scene'],GT=int(e['GT']),return_frame=int(e['return_frame']),visibility_frames=int(e['visibility_frames']),V82_outcome=e['category'],old_ID=int(e['old_ID']),primary_category=category,frames_with_covered_detection=sum(r['IoU_covered_detections']>0 for r in ff),frames_with_unique_correct_detection=sum(r['unique_correct_detections']>0 for r in ff),correct_stage_edges=len(ee),correct_allowed_edges=len(allowed),positive_correct_edges=len(positive),correct_edges_taken_by_other=sum(r['assigned_track'] not in [None,r['old_ID']] for r in allowed),source_has_late_correct_return=late,any_return_bank_ready=any(r['slots']>=2 for r in bb),any_known_wrong_memory_slot=any(r['known_wrong_slots']>0 for r in bb),any_low_visibility_memory_slot=any(r['low_visibility_slots']>0 for r in bb),any_unknown_memory_slot=any(r['unknown_slots']>0 for r in bb)))
 c.write(HERE/'cases35.csv',classified);c.write(HERE/'return_frames.csv',frames);c.write(HERE/'correct_candidate_edges.csv',edges);c.write(HERE/'memory_quality.csv',banks)
 counts=dict(collections.Counter(r['primary_category'] for r in classified));assert sum(counts.values())==35
 c.save(HERE/'summary.json',dict(denominator='35 V82 failures among83 pre-anchored episodes; totalGTepisodes102. This is NOT all35 failures of every V84seed.',counts=counts,checks=checks,window='first five return frames; priority handoff,no_detection,ambiguous,late_return,allowed_assignment_or_no_match,IoU_gate,expired,ineligible. Multi-label evidence retained.',caveats=['Detection coverage only post-NMS cached score>=.1 boxes; cannot inspect boxes removed earlier.','GT-IoU>=.5 coverage and conservative unique-owner detection reported separately.','Learned no-match means all evaluated correct edges nonpositive; not proof OSNet is intrinsically inadequate.','Memory diagnostic bank follows unchanged V82 history, not diverged V84 history; no causal memory-contamination claim.','Archived V82 neural displacements reused; every scene output byte-exact verified.','No model training, tuning, or independent-test claim.'],memory_flags={k:sum(r[k] for r in classified) for k in ['any_return_bank_ready','any_known_wrong_memory_slot','any_low_visibility_memory_slot','any_unknown_memory_slot']}));print(json.dumps(counts,indent=2));c.verify()
if __name__=='__main__':main()

"""Inspect the first CLEAR-confirmed handoff since the last clean GT anchor; no interventions."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'appearance_memory_v84'))
import bootstrap84 as c
import numpy as np,torch,csv,json,collections
from tracker84 import Tracker,make
from fusion import load,scorer
from assignment import iou_matrix
from memory84 import observe
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);O=H/'handoff';O.mkdir(exist_ok=True);parent=c.b.c.verify();m,_=load(c.b.verify()['models'][0]['path']);fn=scorer(m);owner=c.module('v85_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 eps=[e for e in read(c.OUT/'occlusion_episodes.csv') if e['method']=='V82' and e['old_ID_handoff']=='True'];assert len(eps)==9
 matches=read(c.OUT/'tracking/validation/CLEAR_matches.csv');firsts={}
 for e in eps:
  rr=[r for r in matches if r['variant']=='V82' and r['sequence']==e['scene'] and r['track_id']==e['old_ID'] and r['gt_id']!=e['GT'] and int(e['anchor_frame'])<int(r['frame'])+p['boundaries'][e['scene']]<=int(e['return_frame'])+4];assert rr;firsts[e['episode']]=min(int(r['frame'])+p['boundaries'][e['scene']] for r in rr)
 motion=collections.defaultdict(list)
 for r in read(c.b.OUT/'motion_corrections.csv'):
  if r['arm']=='joint_motion':motion[r['sequence'],int(r['frame'])].append(r)
 traces=[];choices=[];checks=[]
 for inp in parent['full_inputs']:
  seq=inp['sequence'];ee=[e for e in eps if e['scene']==seq];z=np.load(next(x['path'] for x in p['inputs'] if x['scene']==seq));gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['info']['validation_frames']+1)};t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[];snap={};local=[]
  def hook(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   for e in ee:
    if not int(e['anchor_frame'])<tt.frame<=int(e['return_frame'])+4:continue
    old=int(e['old_ID']);i=next((i for i,q in enumerate(pool) if q.id==old),None)
    if i is None:continue
    q=pool[i];pf,qf,cos,mask=make(pool,indices,d,v,pred,tt.gallery,tt.frame,tt.fps,ov,allowed);dp,dq=fn(pf,qf);gid=int(e['GT']);g=gg[tt.frame];g=g[(g[:,1]==gid)&(g[:,6]!=0)&(g[:,7]==1)];target=g[0,2:6].copy() if len(g) else None
    if target is not None:target[2:]+=target[:2]
    gtov=iou_matrix([target],d[indices,:4])[0] if target is not None else np.zeros(len(indices));source_owners=[owner(b,gg[f]) for f,b,sc in q.history[-2:]];mem=getattr(tt,'appearance_bank',{}).get(old,[]);bankowners=[owner(x['box'],gg[x['frame']]) for x in mem]
    for j,k in enumerate(indices):
     local.append(dict(episode=e['episode'],scene=seq,frame=tt.frame,GT=gid,old_ID=old,stage=stage,det_index=k,det_owner=owner(d[k,:4],gg[tt.frame]),det_score=float(d[k,4]),source_last_seen=q.last_seen,missing_gap=tt.frame-q.last_seen-1,IoU=float(ov[i,j]),allowed=bool(allowed[i,j]),reward=float(reward[i,j]),EMA_cosine=float(cos[i,j]),modelmask=bool(mask[i,j]),candidate_logit=float(dp[i,j]),no_match_logit=float(dq[i]),intended_GT_IoU=float(gtov[j]),source_recent_owners=';'.join(str(x) for x in source_owners),memory_slots=len(mem),known_wrong_memory_slots=sum(x is not None and x!=gid for x in bankowners),pred_box=';'.join(map(str,pred[old])),det_box=';'.join(map(str,d[k,:4]))))
   return reward,allowed
  t.memory_policy=hook
  for f in range(1,inp['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];expected=[q for q in t.tracks if q.confirmed and q.state=='lost' and 1<=f-q.last_seen-1<=4];mr=motion[seq,f];assert {q.id for q in expected}=={int(r['track_id']) for r in mr};centres={}
   for r in mr:
    q=next(q for q in expected if q.id==int(r['track_id']));b=np.asarray(q.box,np.float32);dis=np.asarray([float(r['neural_dx_WH']),float(r['neural_dy_WH'])],np.float32);neural=(b[:2]+b[2:])/2+dis*(b[2:]-b[:2]);centres[q.id]=.75*(q.filter.F@q.filter.x)[:2]+.25*neural
   local=[];out=t.update(d,v,centres);events=[e for e in t.events if e['frame']==f and e['stage']!='birth'];chosen={(e['track_id'],e['det_index'],e['stage']) for e in events};observe(t,d,v)
   for e in ee:
    if not int(e['anchor_frame'])<f<=int(e['return_frame'])+4:continue
    source=[r for r in local if r['episode']==e['episode']];ev=next((ev for ev in events if ev['track_id']==int(e['old_ID'])),None)
    if ev is None:continue
    r=next(r for r in source if (r['old_ID'],r['det_index'],r['stage'])==(ev['track_id'],ev['det_index'],ev['stage']));r=dict(r);intended=[x for x in source if x['intended_GT_IoU']>=.5];r.update(is_first_CLEAR_handoff=f==firsts[e['episode']],first_CLEAR_handoff_frame=firsts[e['episode']],correct_candidates_in_source_stages=len(intended),allowed_correct_candidates=sum(x['allowed'] for x in intended),best_correct_reward=max((x['reward'] for x in intended if x['allowed']),default=None),EMA_updated=ev['stage'] in ['high','confirmation'],selective_bank_wrote=any(x['frame']==f for x in t.appearance_bank.get(ev['track_id'],[])));traces.append(r)
    if firsts[e['episode']]-2<=f<=firsts[e['episode']]+1:
     for x in source:x=dict(x);x['chosen_by_old_ID']=(x['old_ID'],x['det_index'],x['stage']) in chosen;choices.append(x)
   if f>p['boundaries'][seq]:rows.extend([[ff-p['boundaries'][seq],tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out])
   t.events=[]
   if f%250==0:print('HANDOFF AUDIT',seq,f,flush=True)
  ref=np.loadtxt(c.OUT/'tracking/validation/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);a=np.asarray(rows);assert a.shape==ref.shape and a.tobytes()==ref.tobytes();checks.append(dict(scene=seq,V82_archive_exact=True))
 summary=[]
 for e in eps:
  rr=[r for r in traces if r['episode']==e['episode']];first=next(r for r in rr if r['is_first_CLEAR_handoff']);knownwrong=[r for r in rr if r['det_owner'] is not None and r['det_owner']!=r['GT']];summary.append(dict(**first,earliest_conservative_wrong_owner_frame=min((r['frame'] for r in knownwrong),default=None),last_clean_anchor=int(e['anchor_frame']),episode_low_start=int(e['low_start']),episode_return=int(e['return_frame'])))
 c.write(O/'first_handoffs.csv',summary);c.write(O/'source_observations.csv',traces);c.write(O/'candidate_context.csv',choices);c.save(O/'checks.json',dict(cases=9,checks=checks,first_means='First CLEAR-confirmed differentGT match after the last correct pre-occlusion anchor; earliest conservative-owner mismatch also reported. Unknown crops not forced to a label.',GT_offline_only=True,no_training=True));print('FIRST HANDOFF STAGES',dict(collections.Counter(r['stage'] for r in summary)),flush=True);c.verify()
if __name__=='__main__':main()

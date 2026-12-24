"""Condense repeated extra FNs to their preceding source-assignment events."""
import common91 as c
import json,csv,gzip,pickle,numpy as np,collections
from assignment import iou_matrix
from features import assign
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def main():
 p=c.verify();details=json.loads((c.OUT/'case_evidence.json').read_text());details=[x for x in details if x['case']['scope']=='internal'];groups=collections.defaultdict(list);roots=[];owner=c.module('v91_origin_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 for e in details:
  r=e['case'];groups[r['method'],r['scene'],r['GT'],r['anchor_ID'],r['anchor_frame'] if r['anchor_frame'] is not None else r['extra_FN_run_start']].append(e)
 matches=list(csv.DictReader((c.OUT/'tracking/internal/CLEAR_matches.csv').open()));fullmatches=list(csv.DictReader((c.OUT/'tracking/prefix/CLEAR_matches.csv').open()))
 for inp in c.inputs():
  seq=inp['sequence'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=p['prefix_end'][seq]];gg={f:gt[gt[:,0]==f] for f in range(1,p['prefix_end'][seq]+1)}
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'][:p['prefix_end'][seq]+1].copy();dets=z['boxes'][:off[-1]].copy()
  frames={};stages=collections.defaultdict(list)
  with gzip.open(c.OUT/'traces'/f'{seq}.pkl.gz','rb') as fh:
   while True:
    try:r=pickle.load(fh)
    except EOFError:break
    if r['method'] not in p['models'] and r['method']!='V82':continue
    (frames if r['kind']=='frame' else stages)[r['method'],r['frame']]=r if r['kind']=='frame' else stages[r['method'],r['frame']]+[r]
  def box(f,g):
   a=gg[f];a=a[(a[:,1]==g)&(a[:,6]!=0)&(a[:,7]==1)]
   if len(a)!=1:return None
   b=a[0,2:6].copy();b[2:]+=b[:2];return b
  def candidate(f,k,g):
   if k is None:return dict(det_index=None,GT_IoU=0.,unique_owner=None,box=None)
   b=dets[off[f-1]+k,:4];target=box(f,g);return dict(det_index=int(k),GT_IoU=float(iou_matrix([target],[b])[0,0]) if target is not None else None,unique_owner=owner(b,gg[f]),box=b)
  def stinfo(m,f,tid,stage,g):
   r=next((r for r in stages[m,f] if r['stage']==stage and tid in r['ids']),None)
   if r is None or r['before'] is None:return None
   i=r['ids'].index(tid);actual={r['ids'][a]:r['indices'][b] for a,b in r['pairs']};prior={r['ids'][a]:r['indices'][b] for a,b in assign(r['before'],r['allowed'])};pa=prior.get(tid);aa=actual.get(tid);cols=[]
   for j,k in enumerate(r['indices']):
    x=candidate(f,k,g)
    if x['GT_IoU'] is not None and (x['GT_IoU']>=.5 or k==aa or k==pa):cols.append(dict(**x,IoU=float(r['overlap'][i,j]),allowed=bool(r['allowed'][i,j]),prior_reward=float(r['before'][i,j]),final_reward=float(r['after'][i,j])))
   return dict(frame=f,stage=stage,track_id=tid,prior_choice=candidate(f,pa,g),actual_choice=candidate(f,aa,g),candidate_evidence=cols,prediction=r['predictions'][i],source=r['tracks'][i])
  for (m,s,g,tid,anchor),ee in groups.items():
   if s!=seq:continue
   first=min(x['case']['frame'] for x in ee);last=max(x['case']['frame'] for x in ee);af=ee[0]['case']['anchor_frame'];start=(af+1) if af is not None else max(1,first-1);bad=None;changed=None;overlapchanged=None
   if tid is not None:
    for f in range(start,last+1):
     ev=next((ev for ev in frames[m,f]['events'] if ev['track_id']==tid and ev['stage']!='birth'),None)
     if ev is not None and bad is None:
      a=candidate(f,ev['det_index'],g)
      if a['GT_IoU'] is not None and a['GT_IoU']<.5:bad=dict(**a,frame=f,stage=ev['stage'],decision=stinfo(m,f,tid,ev['stage'],g))
     if f>first:continue
     for st in stages[m,f]:
      if tid not in st['ids'] or st['before'] is None:continue
      q=stinfo(m,f,tid,st['stage'],g);pa=q['prior_choice'];aa=q['actual_choice']
      if pa['det_index']==aa['det_index']:continue
      if overlapchanged is None:overlapchanged=q
      if changed is None and pa['GT_IoU'] is not None and pa['GT_IoU']>=.5 and (aa['GT_IoU'] is None or aa['GT_IoU']<.5):changed=q
   hand=[]
   if tid is not None and af is not None:
    for r in matches:
     if r['variant']==m and r['sequence']==seq and int(r['track_id'])==tid and int(r['gt_id'])!=g:
      ff=int(r['frame'])+p['train_end'][seq]
      if af<ff<=last:hand.append((ff,int(r['gt_id'])))
   hand.sort();handoff=dict(frame=hand[0][0],other_GT=hand[0][1],source_event=next((e for e in frames[m,hand[0][0]]['events'] if e['track_id']==tid),None)) if hand else None
   # Source removal timestamp (confirmation discard or TTL expiry) within this diagnostic interval.
   removed=None
   if tid is not None:
    for f in range(start,last+1):
     pre=next((q for q in frames[m,f]['pre'] if q['id']==tid),None);alive=any(q['id']==tid for q in frames[m,f]['post'])
     if pre is not None and not alive:removed=dict(frame=f,last_seen=pre['last_seen'],gap=f-pre['last_seen']-1,confirmed=pre['confirmed']);break
   roots.append(dict(method=m,scene=seq,GT=g,anchor_ID=tid,anchor_frame=af,first_extra_FN=first,last_extra_FN=last,lost_GT_frames=len(ee),primary_reasons=dict(collections.Counter(e['case']['primary_reason'] for e in ee)),first_bad_observation=bad,first_native_handoff=handoff,first_residual_changed_correct_choice=changed,first_any_residual_choice_change=overlapchanged,source_removal=removed))
  print('SOURCE ORIGINS',seq,len(roots),flush=True)
 (c.OUT/'source_origins.json').write_text(json.dumps(roots,default=plain,indent=2));rows=[]
 for r in roots:
  bad=r['first_bad_observation'];ch=r['first_residual_changed_correct_choice'];hand=r['first_native_handoff'];rem=r['source_removal'];rows.append(dict(method=r['method'],scene=r['scene'],GT=r['GT'],anchor_ID=r['anchor_ID'],anchor_frame=r['anchor_frame'],first_extra_FN=r['first_extra_FN'],last_extra_FN=r['last_extra_FN'],lost_GT_frames=r['lost_GT_frames'],first_bad_frame=bad['frame'] if bad else None,first_bad_stage=bad['stage'] if bad else None,first_bad_unique_owner=bad['unique_owner'] if bad else None,first_native_handoff_frame=hand['frame'] if hand else None,handoff_GT=hand['other_GT'] if hand else None,first_head_changed_correct_choice_frame=ch['frame'] if ch else None,first_head_changed_correct_choice_stage=ch['stage'] if ch else None,removed_frame=rem['frame'] if rem else None))
 c.write(c.OUT/'source_origins.csv',rows);print(json.dumps(rows,indent=2));c.verify()
if __name__=='__main__':main()

import common94 as c
import json,csv,gzip,pickle,collections,numpy as np,bisect
from assignment import iou_matrix

def read(path):return list(csv.DictReader(open(path)))
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def main():
 p=c.verify();r=read(p['native_matches']);methods=['V82','Official_ByteTrack','Own_KF_same_matching'];hits={m:{(x['sequence'],int(x['gt_id']),int(x['frame'])+p['train_end'][x['sequence']]):x for x in r if x['variant']==m} for m in methods};sw={m:{k for k,x in rr.items() if x['IDSW']=='True'} for m,rr in hits.items()};extra=sw['V82']-sw['Official_ByteTrack'];ohist=collections.defaultdict(list);vhist=collections.defaultdict(list)
 for k,x in hits['V82'].items():vhist[k[:2]].append((k[2],int(x['track_id'])))
 for k,x in hits['Official_ByteTrack'].items():ohist[k[:2]].append((k[2],int(x['track_id'])))
 for vals in list(vhist.values())+list(ohist.values()):vals.sort()
 owner=c.module('v94_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;rows=[];details=[]
 for inp in c.a.inputs():
  seq=inp['sequence'];N=p['prefix_end'][seq];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};spec=next(x for x in p['cache'] if x['scene']==seq)
  with np.load(spec['path']) as z:off=z['offsets'][:N+1].copy();dets=z['boxes'][:off[-1]].copy();vec=z['reid'][:off[-1]].copy()
  frames={};stages=collections.defaultdict(list);history=collections.defaultdict(list)
  with gzip.open(p['traces'][seq]['path'],'rb') as fh:
   while True:
    try:q=pickle.load(fh)
    except EOFError:break
    if q['method']!='V82':continue
    if q['kind']=='frame':
     frames[q['frame']]=q
     for e in q['events']:history[e['track_id']].append(e)
    else:stages[q['frame']].append(q)
  ocache={}
  def own(f,k):
   key=f,k
   if key not in ocache:ocache[key]=owner(dets[off[f-1]+k,:4],gg[f])
   return ocache[key]
  def at(f,k):return dets[off[f-1]+k]
  def owners(tid,f):return [(x['frame'],own(x['frame'],x['det_index'])) for x in history[tid] if x['frame']<f][-2:]
  def edges(f,tid,k):
   out=[]
   for st in stages[f]:
    if tid not in st['ids'] or k not in st['indices']:continue
    i=st['ids'].index(tid);j=st['indices'].index(k);out.append(dict(stage=st['stage'],minimum=st['minimum'],IoU=float(st['overlap'][i,j]),allowed=bool(st['allowed'][i,j]),reward=float(st['before'][i,j]) if st['before'] is not None else None,choice=next((st['indices'][b] for a,b in st['pairs'] if st['ids'][a]==tid),None),prediction=st['predictions'][i]))
   return out
  for sq,g,f in sorted(extra):
   if sq!=seq:continue
   cur=hits['V82'][sq,g,f];new=int(cur['track_id']);vh=vhist[sq,g];i=bisect.bisect_left(vh,(f,-1));pf,old=vh[i-1];fr=frames[f];event=next(e for e in fr['events'] if e['track_id']==new);k=event['det_index'];pre={q['id']:q for q in fr['pre']};post={q['id']:q for q in fr['post']};newowners=owners(new,f);oldowners=owners(old,f);new_known=[x[1] for x in newowners];target=gt[(gt[:,0]==f)&(gt[:,1]==g)&(gt[:,6]!=0)&(gt[:,7]==1)][0,2:6].copy();target[2:]+=target[:2];d=at(f,k);oe=edges(f,old,k);old_event=next((e for e in fr['events'] if e['track_id']==old),None);og=next((ggg for (s,ggg,ff),x in hits['V82'].items() if s==seq and ff==f and int(x['track_id'])==old),None);ocur=hits['Official_ByteTrack'].get((seq,g,f));oh=ohist[seq,g];prior=[(ff,tid) for ff,tid in oh if ff<f];po=prior[-1] if prior else None;official='current_GT_unmatched' if ocur is None else 'first_internal_match' if po is None else 'stable_since_previous_official_match' if int(ocur['track_id'])==po[1] else 'official_switch_same_event'
   # Stronger stability check over the exact V82 anchor-to-switch interval.
   oanchor=[(ff,tid) for ff,tid in oh if ff<=pf];oanchor=oanchor[-1] if oanchor else None;stable_interval=ocur is not None and oanchor is not None and int(ocur['track_id'])==oanchor[1] and len({tid for ff,tid in oh if pf<=ff<=f})<=1
   if event['stage']=='confirmation':reason='new_track_confirmation_after_old_ID_loss'
   elif len(new_known)==2 and all(x==g for x in new_known):reason='new_ID_already_observed_same_GT_before_native_switch'
   elif len(new_known)==2 and new_known[0] is not None and new_known[0]==new_known[1] and new_known[0]!=g:reason='confirmed_source_handoff_from_other_GT'
   else:reason='confirmed_source_ambiguous_or_mixed_history'
   source=pre.get(old);alive=source is not None and source['confirmed'] and f-source['last_seen']-1<=fr['config']['max_missed']
   if not alive:block='old_source_expired_or_absent'
   elif old_event and old_event['det_index']!=k:block='old_source_used_another_detection'
   elif any(e['allowed'] and e['reward'] is not None and e['reward']>0 for e in oe):block='positive_edge_lost_global_assignment'
   elif any(e['allowed'] for e in oe):block='original_reward_nonpositive'
   elif oe:block='IoU_gate_rejected'
   elif d[4]<fr['config']['high'] and f-source['last_seen']-1>fr['config']['low_recovery_gap']:block='low_recovery_gap_ineligible'
   else:block='not_in_same_stage_candidate_pool'
   raw=np.asarray(fr['outputs']).reshape(-1,7);oldoverlap=next((float(iou_matrix([target],[x[2:6]])[0,0]) for x in raw if int(x[1])==old),None)
   # First observed ownership anomaly after old GT anchor; conservative labels may be unknown.
   early=[]
   for ev in history[old]:
    if pf<ev['frame']<=f:
     who=own(ev['frame'],ev['det_index'])
     if who!=g:early.append(dict(frame=ev['frame'],stage=ev['stage'],det_index=ev['det_index'],unique_owner=who));break
   row=dict(scene=seq,GT=g,frame=f,previous_GT_match_frame=pf,old_ID=old,new_ID=new,native_GT_match_gap=f-pf,stage=event['stage'],detection=k,score=float(d[4]),detection_unique_owner=own(f,k),detection_GT_IoU=float(iou_matrix([target],[d[:4]])[0,0]),primary_reason=reason,old_source_blocker=block,old_source_alive=alive,old_source_last_seen=source['last_seen'] if source else None,old_source_now_matches_GT=og,old_output_GT_IoU=oldoverlap,official_status=official,official_current_ID=int(ocur['track_id']) if ocur else None,official_anchor_ID=oanchor[1] if oanchor else None,official_stable_across_V82_interval=stable_interval,same_switch_with_motion_off=(sq,g,f) in sw['Own_KF_same_matching'])
   rows.append(row);details.append(dict(case=row,new_source_last_two_owners=newowners,old_source_last_two_owners=oldowners,new_source_pre=pre.get(new),old_source_pre=source,old_source_post=post.get(old),old_source_current_event=old_event,old_source_edges_to_current_detection=oe,old_source_first_anomaly_after_anchor=early[0] if early else None,current_detection=d.tolist(),GT_box=target.tolist(),new_source_edges=edges(f,new,k)))
 c.write(c.OUT/'extra_IDSW_cases.csv',rows);(c.OUT/'extra_IDSW_evidence.json').write_text(json.dumps(details,default=plain,indent=2));summary=dict(V82_IDSW=len(sw['V82']),official_IDSW=len(sw['Official_ByteTrack']),shared_events=len(sw['V82']&sw['Official_ByteTrack']),V82_only=len(extra),official_only=len(sw['Official_ByteTrack']-sw['V82']),net_extra=len(sw['V82'])-len(sw['Official_ByteTrack']),all_V82_only_events_persist_motion_off=all(x['same_switch_with_motion_off'] for x in rows),official_status=dict(collections.Counter(x['official_status'] for x in rows)),primary_reasons=dict(collections.Counter(x['primary_reason'] for x in rows)),old_source_blockers=dict(collections.Counter(x['old_source_blocker'] for x in rows)),official_stable_across_V82_interval=sum(x['official_stable_across_V82_interval'] for x in rows),GT_ownership_unknown_current=sum(x['detection_unique_owner'] is None for x in rows),scope='Exact event keys, not track-ID numbers. Current decisions describe observed blocks; initial errors can precede switch frame. Unknown crops never called wrong person. Native ID switches can occur with overlapping outputs and stable source ownership. All reused development data.')
 assert summary['V82_only']-summary['official_only']==summary['net_extra'];c.save(c.OUT/'audit_summary.json',summary);print(json.dumps(summary,indent=2));print('CASES',json.dumps(rows,indent=2));c.verify()
if __name__=='__main__':main()

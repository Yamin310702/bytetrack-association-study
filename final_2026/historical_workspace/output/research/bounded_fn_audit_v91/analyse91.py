"""Offline FN accounting, GT-free trace interpretation and local counterfactuals.
Run in the Torch/NumPy1 environment to reproduce the original memory-bank arithmetic.
"""
import common91 as c
import json,csv,gzip,pickle,collections,bisect,types,numpy as np
from assignment import iou_matrix
from features import assign
from memory84 import observe,candidate_group
def read(p):return list(csv.DictReader(p.open()))
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def main():
 p=c.verify();methods=['V82']+list(p['models']);allhits={};hist={};inversehist={};retention=json.load(gzip.open(c.OUT/'preprocessing_retention.json.gz','rt'));summary=[];cases=[];details=[];episodes=[];checks=collections.Counter();owner=c.module('v91_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 for phase in ['prefix','internal']:
  mm=read(c.OUT/'tracking'/phase/'CLEAR_matches.csv');allhits[phase]={m:{} for m in methods};hist[phase]=collections.defaultdict(list);inversehist[phase]=collections.defaultdict(list)
  for r in mm:
   m=r['variant']
   if m not in methods:continue
   seq=r['sequence'];f=int(r['frame'])+(p['train_end'][seq] if phase=='internal' else 0);g=int(r['gt_id']);tid=int(r['track_id']);allhits[phase][m][seq,g,f]=tid;hist[phase][m,seq,g].append((f,tid));inversehist[phase][m,seq,tid].append((f,g))
  for rr in hist[phase].values():rr.sort()
  for rr in inversehist[phase].values():rr.sort()
 def previous(phase,method,seq,g,f):
  rr=hist[phase][method,seq,g];i=bisect.bisect_left(rr,(f,-1))
  if i:return rr[i-1]
  if phase=='internal':
   rr=hist['prefix'][method,seq,g];i=bisect.bisect_right(rr,(p['train_end'][seq],10**12));return rr[i-1] if i else None
  return None
 needed=collections.defaultdict(set);anchors=collections.defaultdict(set)
 for phase in ['prefix','internal']:
  for m in p['models']:
   lost=set(allhits[phase]['V82'])-set(allhits[phase][m]);gained=set(allhits[phase][m])-set(allhits[phase]['V82']);summary.append(dict(scope=phase,method=m,lost_GT_frames=len(lost),gained_GT_frames=len(gained),net_extra_FN=len(lost)-len(gained)))
   for seq,g,f in lost:
    needed[m,seq,f].add(g);a=previous(phase,m,seq,g,f)
    if a:anchors[m,seq,f].add(a[1])
 for inp in c.inputs():
  seq=inp['sequence'];N=p['prefix_end'][seq];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};spec=next(x for x in p['cache'] if x['scene']==seq)
  with np.load(spec['path']) as z:off=z['offsets'][:N+1].copy();dets=z['boxes'][:off[-1]].copy();vec=z['reid'][:off[-1]].copy()
  def at(f):lo,hi=off[f-1:f+1];return dets[lo:hi],vec[lo:hi]
  ocache={}
  def own(f,box):
   k=int(f),tuple(box)
   if k not in ocache:ocache[k]=owner(box,gg[int(f)])
   return ocache[k]
  def gb(f,g):
   r=gg[f];r=r[(r[:,1]==g)&(r[:,6]!=0)&(r[:,7]==1)];assert len(r)==1,(seq,f,g);b=r[0,2:6].copy();b[2:]+=b[:2];return b
  frames={};stages=collections.defaultdict(list);banks={m:types.SimpleNamespace(appearance_bank={},frame=0,tracks=[],events=[]) for m in p['models']};stagecounter=0
  with gzip.open(c.OUT/'traces'/f'{seq}.pkl.gz','rb') as fh:
   while True:
    try:r=pickle.load(fh)
    except EOFError:break
    m=r['method'];f=r['frame']
    if m not in methods:continue
    if r['kind']=='stage':
     r['key']=stagecounter;stagecounter+=1;stages[m,f].append(r)
     if r['before'] is not None and m in p['models']:
      assert np.array_equal(np.sign(r['before'][r['allowed']]),np.sign(r['after'][r['allowed']]));checks['bounded_edges_sign_verified']+=int(r['allowed'].sum())
     r['nn_status']={}
     if m in p['models'] and r['stage']!='confirmation' and needed[m,seq,f]:
      fake=banks[m];fake.frame=f;fake.fps=inp['info']['fps'];d,v=at(f);pred=dict(zip(r['ids'],r['predictions']))
      for i,q in enumerate(r['tracks']):
       recent=[own(ff,b) for ff,b,s in q['recent']];relevant=q['id'] in anchors[m,seq,f] or any(g in recent for g in needed[m,seq,f])
       if not relevant:continue
       obj=types.SimpleNamespace(id=q['id'],box=q['box'],last_seen=q['last_seen']);mem=fake.appearance_bank.get(q['id'],[]);group=candidate_group(fake,obj,r['indices'],d,v,pred);status='no_ready_memory_or_candidate' if group is None else 'incomplete_candidate_graph' if not all(r['indices'][j] in group['indices'] for j in np.flatnonzero(r['allowed'][i])) else 'applied';r['nn_status'][q['id']]=dict(status=status,memory_slots=len(mem),candidate_indices=group['indices'] if group is not None else [])
       if status!='applied':assert np.array_equal(r['before'][i],r['after'][i]);checks['NN_bypass_rows_verified']+=1
    else:
     frames[m,f]=r
     if m in p['models']:
      fake=banks[m];fake.frame=f;fake.events=r['events'];fake.tracks=[types.SimpleNamespace(id=q['id'],last_seen=q['last_seen'],confirmed=q['confirmed']) for q in r['post']];d,v=at(f);observe(fake,d,v)
  priorcache={};rowcache={}
  def pairs(r,prior=False):
   if not prior:return {r['ids'][i]:r['indices'][j] for i,j in r['pairs']}
   if r['key'] not in priorcache:priorcache[r['key']]={r['ids'][i]:r['indices'][j] for i,j in assign(r['before'],r['allowed'])}
   return priorcache[r['key']]
  def rowoff(r,i):
   key=r['key'],i
   if key not in rowcache:
    x=r['after'].copy();x[i]=r['before'][i];rowcache[key]={r['ids'][a]:r['indices'][b] for a,b in assign(x,r['allowed'])}
   return rowcache[key]
  def retset(phase,m,f):
   ix=f-1-(p['train_end'][seq] if phase=='internal' else 0);return set(retention[phase+'|'+m+'|'+seq]['tracker_ids'][ix])
  for phase in ['prefix','internal']:
   for m in p['models']:
    lost=sorted((g,f) for s,g,f in set(allhits[phase]['V82'])-set(allhits[phase][m]) if s==seq);runstarts={};lasts={}
    for g,f in lost:
     if lasts.get(g)!=f-1:runstarts[g]=f
     lasts[g]=f;runstart=runstarts[g];case=f'{phase}:{m}:{seq}:G{g}:{f}';fr=frames[m,f];d,v=at(f);target=gb(f,g);ovs=iou_matrix([target],d[:,:4])[0];good=set(np.flatnonzero(ovs>=.5-1e-12).tolist());assert good;clean={k for k in good if own(f,d[k,:4])==g};a=previous(phase,m,seq,g,f);anchor=a[1] if a else None;pre={q['id']:q for q in fr['pre']};post={q['id']:q for q in fr['post']};evs={e['track_id']:e for e in fr['events']};base_tid=allhits[phase]['V82'][seq,g,f];baseev=next(e for e in frames['V82',f]['events'] if e['track_id']==base_tid);refk=baseev['det_index'];assert refk in good;outputs=np.asarray(fr['outputs']).reshape(-1,7);out_ids={int(o[1]) for o in outputs};cover=[(int(o[1]),next(e['det_index'] for e in fr['events'] if e['track_id']==int(o[1]))) for o in outputs if iou_matrix([target],[o[2:6]])[0,0]>=.5-1e-12];ret=retset(phase,m,f);native_assigned={tid:gid for (sq,gid,ff),tid in allhits[phase][m].items() if sq==seq and ff==f}
     linked=set([anchor]) if anchor is not None else set();recent_clean=set()
     for tid,q in pre.items():
      who=[own(ff,b) for ff,b,sc in q['recent']]
      if who and all(x==g for x in who):linked.add(tid)
      if len(who)>=2 and all(x==g for x in who):recent_clean.add(tid)
     alive={tid for tid in linked if tid in pre and pre[tid]['confirmed'] and f-pre[tid]['last_seen']-1<=fr['config']['max_missed']};entries=[];cf=[];gates=[];eligible=[]
     for st in stages[m,f]:
      for i,tid in enumerate(st['ids']):
       if tid not in linked:continue
       for j,k in enumerate(st['indices']):
        if k not in good:continue
        record=dict(stage=st['stage'],track_id=tid,det_index=k,det_score=float(d[k,4]),GT_IoU=float(ovs[k]),unique_owner=own(f,d[k,:4]),IoU=float(st['overlap'][i,j]),allowed=bool(st['allowed'][i,j]),prior_reward=float(st['before'][i,j]) if st['before'] is not None else None,final_reward=float(st['after'][i,j]) if st['after'] is not None else None,prediction=st['predictions'][i],source=st['tracks'][i],nn_status=st['nn_status'].get(tid,dict(status='not_a_residual_stage')),actual_choice=pairs(st).get(tid));entries.append(record)
        if st['stage']=='confirmation':continue
        eligible.append(record)
        if record['allowed']:
         record['prior_choice']=pairs(st,True).get(tid)
         if record['prior_choice'] in good and record['actual_choice'] not in good:
          cf.append(dict(record,own_row_off_choice=rowoff(st,i).get(tid),same_source_recent_clean=tid in recent_clean))
        else:
         pred=np.array(st['predictions'][i]);wh=pred[2:]-pred[:2];detcentre=(d[k,:2]+d[k,2:4])/2;perfect=np.r_[detcentre-wh/2,detcentre+wh/2];samecentre=float(iou_matrix([perfect],d[[k],:4])[0,0]);alt=pred.copy();cent=fr['V82_centres'].get(tid)
         if cent is not None:alt+=np.tile(cent-(alt[:2]+alt[2:])/2,2)
         gates.append(dict(track_id=tid,det_index=k,stage=st['stage'],IoU=record['IoU'],V82_centre_IoU=float(iou_matrix([alt],d[[k],:4])[0,0]),perfect_centre_IoU=samecentre,minimum=st['minimum']))
     # Actual fate of the very detection that was a V82 true positive.
     ref_event=next((e for e in fr['events'] if e['det_index']==refk),None);terminal='reference_box_output' if ref_event and ref_event['track_id'] in out_ids else 'reference_high_box_pending_birth' if ref_event and ref_event['stage']=='birth' else 'reference_low_box_unassigned_no_birth' if d[refk,4]<fr['config']['high'] else 'reference_high_box_not_output'
     source_other=[evs[tid] for tid in alive if tid in evs and evs[tid]['det_index'] not in good];earlier=[e for e in source_other if e['stage']=='high' and d[refk,4]<fr['config']['high']];allowed=[r for r in eligible if r['allowed']];positive=[r for r in allowed if r['final_reward']>0];tent=[q for q in fr['pre'] if not q['confirmed'] and own(q['last_seen'],q['box'])==g];pending=[q for q in fr['post'] if not q['confirmed'] and q['last_seen']==f and any(e['track_id']==q['id'] and e['det_index'] in good for e in fr['events'])]
     if cover:
      if any(tid in ret for tid,k in cover):reason='output_present_native_assignment_conflict'
      else:reason='output_present_removed_by_preprocessing'
     elif cf:reason='residual_changes_prior_assignment'
     elif earlier:reason='earlier_high_stage_uses_source_before_correct_low'
     elif allowed and not positive:reason='prior_nonpositive_rejection_preserved_by_bound'
     elif positive:reason='positive_correct_edges_lose_global_assignment'
     elif source_other:reason='source_matches_other_box_without_local_head_restoration'
     elif alive and all(d[k,4]<fr['config']['high'] for k in good) and all(f-pre[tid]['last_seen']-1>fr['config']['low_recovery_gap'] for tid in alive):reason='low_score_recovery_gap_ineligible'
     elif gates:reason='IoU_gate_rejects_linked_source'
     elif anchor is not None and anchor not in alive:reason='previous_source_expired_or_not_live'
     elif tent:reason='tentative_confirmation_not_completed'
     elif pending:reason='new_high_track_waiting_confirmation_no_linked_source'
     else:reason='no_linked_confirmed_source_low_score_no_birth'
     # First observation anomaly after the last native correct anchor; diagnostic, not a proven future recovery.
     anomaly=None
     if a and anchor is not None:
      for ff in range(a[0]+1,f+1):
       oldev=next((e for e in frames[m,ff]['events'] if e['track_id']==anchor and e['stage']!='birth'),None)
       if oldev is None:continue
       dd,_=at(ff);ggid=gg[ff][gg[ff][:,1]==g]
       if len(ggid)!=1:continue
       ov=float(iou_matrix([gb(ff,g)],dd[[oldev['det_index']],:4])[0,0])
       if ov<.5:
        origin=next((s for s in stages[m,ff] if s['stage']==oldev['stage'] and anchor in s['ids']),None);pp=pairs(origin,True).get(anchor) if origin and origin['before'] is not None else None;anomaly=dict(frame=ff,stage=oldev['stage'],det_index=oldev['det_index'],GT_IoU=ov,unique_owner=own(ff,dd[oldev['det_index'],:4]),prior_choice=pp,actual_choice=oldev['det_index']);break
     unsafe=False
     if a:
      rr=inversehist[phase][m,seq,anchor];unsafe=any(ff>a[0] and ff<f and gg0!=g for ff,gg0 in rr)
     r=dict(case=case,scope=phase,method=m,scene=seq,GT=g,frame=f,extra_FN_run_start=runstart,first_frame_of_run=f==runstart,primary_reason=reason,terminal_status=terminal,baseline_track=base_tid,baseline_stage=baseev['stage'],reference_detection=refk,reference_score=float(d[refk,4]),useful_detections=len(good),unique_same_person_detections=len(clean),raw_output_covering_GT=len(cover),retained_output_covering_GT=sum(tid in ret for tid,k in cover),ignored_output_covering_GT=sum(tid not in ret for tid,k in cover),reference_box_output=any(k==refk for tid,k in cover),anchor_frame=a[0] if a else None,anchor_ID=anchor,linked_source_ids=';'.join(map(str,sorted(linked))),recent_clean_source_ids=';'.join(map(str,sorted(recent_clean))),live_confirmed_linked_sources=len(alive),source_handoff_after_anchor=unsafe,pending_high_tracks=len(pending),tentative_preexisting_sources=len(tent),correct_edges_allowed=len(allowed),positive_correct_edges=len(positive),head_off_local_restores_useful_match=bool(cf),head_off_restores_unique_clean_source=any(x['unique_owner']==g and x['same_source_recent_clean'] for x in cf),own_row_off_restores=any(x['own_row_off_choice'] in good for x in cf),V82_centre_opens_gate=any(x['V82_centre_IoU']>=x['minimum'] for x in gates),perfect_centre_still_fails_gate_size=bool(gates) and all(x['perfect_centre_IoU']<x['minimum'] for x in gates),NN_bypassed_on_some_linked_rows=any(x['nn_status']['status'] in ['no_ready_memory_or_candidate','incomplete_candidate_graph'] for x in eligible),first_observation_anomaly_frame=anomaly['frame'] if anomaly else None,first_observation_anomaly_stage=anomaly['stage'] if anomaly else None)
     cases.append(r);details.append(dict(case=r,good_detection_indices=sorted(good),reference_detection_box=d[refk,:4],GT_box=target,raw_output_coverage=[dict(track=tid,det_index=k,assigned_GT=native_assigned.get(tid),retained=tid in ret) for tid,k in cover],candidate_evidence=entries,head_off_counterfactuals=cf,gate_diagnostics=gates,earlier_stage_commits=earlier,source_other_commits=source_other,pending_sources=pending,tentative_sources=tent,anchor_pre_state=pre.get(anchor),first_observation_anomaly=anomaly))
  print('FN CLASSIFIED',seq,len(cases),flush=True)
 c.write(c.OUT/'FN_accounting.csv',summary);c.write(c.OUT/'all_prefix_extra_FN_cases.csv',[r for r in cases if r['scope']=='prefix']);c.write(c.OUT/'internal_extra_FN_cases.csv',[r for r in cases if r['scope']=='internal']);(c.OUT/'case_evidence.json').write_text(json.dumps(details,default=plain,indent=2))
 for phase in ['prefix','internal']:
  for m in p['models']:
   rr=[r for r in cases if r['scope']==phase and r['method']==m];ep=collections.defaultdict(list)
   for r in rr:ep[r['scene'],r['GT'],r['extra_FN_run_start']].append(r)
   for (seq,g,start),r in ep.items():episodes.append(dict(scope=phase,method=m,scene=seq,GT=g,start=start,end=max(x['frame'] for x in r),lost_GT_frames=len(r),first_reason=r[0]['primary_reason'],first_terminal=r[0]['terminal_status']))
 c.write(c.OUT/'extra_FN_runs.csv',episodes);native=read(c.OUT/'tracking/internal/combined_metrics.csv');controls=[];bm={r['variant']:r for r in native}
 for s in p['seeds']:
  controls.append(dict(seed=s,V82_FN=int(bm['V82']['FN']),motion_only_FN=int(bm[f'motion_only_s{s}']['FN']),bounded_FN=int(bm[f'bound_only_s{s}']['FN']),V82_IDSW=int(bm['V82']['IDSW']),motion_only_IDSW=int(bm[f'motion_only_s{s}']['IDSW']),bounded_IDSW=int(bm[f'bound_only_s{s}']['IDSW'])))
 c.write(c.OUT/'motion_controls.csv',controls);counts={phase:{m:dict(collections.Counter(r['primary_reason'] for r in cases if r['scope']==phase and r['method']==m)) for m in p['models']} for phase in ['prefix','internal']};internal=[r for r in cases if r['scope']=='internal'];c.save(c.OUT/'analysis.json',dict(accounting=summary,reason_counts=counts,internal_seed_specific_lost=len(internal),internal_unique_GT_frames=len({(r['scene'],r['GT'],r['frame']) for r in internal}),internal_unique_people=len({(r['scene'],r['GT']) for r in internal}),internal_runs=sum(e['scope']=='internal' for e in episodes),controls=controls,checks=dict(checks),internal_flags={key:sum(bool(r[key]) for r in internal) for key in ['head_off_local_restores_useful_match','head_off_restores_unique_clean_source','own_row_off_restores','V82_centre_opens_gate','perfect_centre_still_fails_gate_size','source_handoff_after_anchor','NN_bypassed_on_some_linked_rows']},scope_note='Prefix diagnostics only. Internal419frames retain archived V90 evaluation context. Full1393prefix is a training/development diagnostic, not an independent test. Local stage counterfactuals are not full-rollout recovery claims. Source IDs are previous CLEAR anchors and/or conservative same-GT recent observations; uncertain owners remain unknown. NN candidate-group exclusion bypasses residual scoring, it does not delete original matching edges.',no_training_or_tuning=True,no_DanceTrack_inputs=True));print(json.dumps(dict(accounting=summary,internal_counts=counts['internal'],controls=controls,checks=dict(checks)),indent=2));c.verify()
if __name__=='__main__':main()

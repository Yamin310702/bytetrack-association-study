"""Offline evidence classification; uncertain source identities stay explicitly unresolved."""
from pathlib import Path
import sys,json,csv,gzip,collections,statistics
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';SOURCE=HERE.parent/'independent_dancetrack_v35/results';sys.path.insert(0,str(HERE));from audit import iou,write,frag_events,METHODS,SEEDS

def main():
 summary=json.loads((OUT/'summary.json').read_text());ready=json.loads((SOURCE/'readiness.json').read_text());infos={s['sequence']:s for s in ready['sequences']};loss=[r for r in csv.DictReader((OUT/'events.csv').open()) if r['type']=='lost'];switch_rows=[];frag_rows=[];cover_rows=[]
 for seq,info in infos.items():
  z=np.load(OUT/'ledger'/f'{seq}.npz');g=z['GT'];gb=g[:,2:6].copy();gb[:,2:]+=gb[:,:2];byf={f:np.flatnonzero(g[:,0]==f) for f in range(1,info['frames']+1)};presence=collections.defaultdict(set)
  for row in g:presence[int(row[1])].add(int(row[0]))
  for m in METHODS:
   tr=z[m+'_track'];sw=z[m+'_IDSW'];prev={};track_owner={};p=SOURCE/'trackers'/m/'data'/f'{seq}.txt';out=np.loadtxt(p,delimiter=',',ndmin=2);out[:,4:6]+=out[:,2:4];num=np.bincount(out[:,0].astype(int),minlength=info['frames']+1);fragset=set(frag_events(g,tr,num,info['frames']))
   for k in np.flatnonzero(tr>=0):
    f,identity=int(g[k,0]),int(g[k,1]);tid=int(tr[k]);old=prev.get(identity);other=track_owner.get(tid);is_switch=old is not None and old[1]!=tid;assert is_switch==bool(sw[k]);gap=0 if old is None else f-old[0]-1;all_annotated=old is not None and all(t in presence[identity] for t in range(old[0]+1,f));kind='consecutive_frames' if gap==0 else ('gap_GT_annotated' if all_annotated else 'gap_GT_annotation_absent')
    if is_switch:switch_rows.append(dict(sequence=seq,method=m,frame=f,gt_id=identity,previous_frame=old[0],previous_track=old[1],new_track=tid,gap=gap,context=kind,new_track_previous_GT='' if other is None else other[1],new_track_was_other_GT=other is not None and other[1]!=identity))
    if (f,identity) in fragset:frag_rows.append(dict(sequence=seq,method=m,frame=f,gt_id=identity,previous_frame=old[0] if old else '',gap=gap,context=kind,same_track_ID=old is not None and old[1]==tid))
    prev[identity]=(f,tid);track_owner[tid]=(f,identity)
   # Directly check covering-output losses: which GT received each covering box?
   if m=='IoU_KF':continue
   seed=int(m.split('_s')[-1]);rr=[r for r in loss if r['sequence']==seq and int(r['seed'])==seed and r['covering_output']=='True']
   for r in rr:
    f=int(r['frame']);identity=int(r['gt_id']);ix=byf[f];target=ix[np.flatnonzero(g[ix,1]==identity)[0]];o=out[out[:,0]==f];ov=iou(gb[target:target+1],o[:,2:6])[0];cover=o[ov>=.5];owners={int(tr[k]):int(g[k,1]) for k in ix if tr[k]>=0};assert len(cover)>0
    assigned=[owners.get(int(row[1])) for row in cover];cover_rows.append(dict(sequence=seq,seed=seed,frame=f,gt_id=identity,covering_output_count=len(cover),covering_assigned_to_other_GT=sum(x is not None and x!=identity for x in assigned),covering_unmatched=sum(x is None for x in assigned),covering_track_ids='|'.join(str(int(a[1])) for a in cover),assigned_GT_ids='|'.join('unmatched' if x is None else str(x) for x in assigned)))
 write(OUT/'IDSW_context.csv',switch_rows);write(OUT/'Frag_context.csv',frag_rows);write(OUT/'covering_output_losses.csv',cover_rows)
 rows=[]
 for seq in summary['deep_scenes']:
  meta=json.loads((OUT/'snapshots'/f'{seq}.json.check.json').read_text());assert meta['observer_output_byte_exact']
  with gzip.open(OUT/'snapshots'/f'{seq}.json.gz','rt') as h:snap={r['frame']:r for r in json.load(h)['snapshots']}
  z=np.load(OUT/'ledger'/f'{seq}.npz');g=z['GT'];gb=g[:,2:6].copy();gb[:,2:]+=gb[:,:2];byf={f:np.flatnonzero(g[:,0]==f) for f in range(1,infos[seq]['frames']+1)};cache=np.load(SOURCE/'cache'/f'{seq}.npz');fps=infos[seq]['fps'];owner_memo={}
  def owner(f,box):
   key=(f,*box)
   if key not in owner_memo:
    ix=byf[f];ov=iou(np.asarray(box,float)[None],gb[ix])[0];ii=np.flatnonzero(ov>=.5);owner_memo[key]=int(g[ix[ii[0]],1]) if len(ii)==1 else None
   return owner_memo[key]
  def anchor(t):
   hh=t['history']
   if len(hh)<2:return None
   owners=[owner(int(h['frame']),h['box']) for h in hh];return owners[0] if owners[0] is not None and owners[0]==owners[1] else None
  rr=[r for r in loss if r['sequence']==seq and int(r['seed'])==summary['deep_seed']]
  for event in rr:
   f=int(event['frame']);identity=int(event['gt_id']);state=snap[f];lo,hi=cache['offsets'][f-1:f+1];d=cache['boxes'][lo:hi];ix=byf[f];gi=ix[np.flatnonzero(g[ix,1]==identity)[0]];ov=iou(gb[gi:gi+1],d[:,:4])[0];candidates=np.flatnonzero(ov>=.5).tolist();assert candidates
   sources=[t for t in state['pre_tracks'] if anchor(t)==identity];outputs=set(state['output_track_ids']);tentative=[e['track_id'] for e in state['events'] if e['stage']=='birth' and e['det_index'] in candidates and e['track_id'] not in outputs]
   result=dict(sequence=seq,seed=summary['deep_seed'],frame=f,gt_id=identity,category='',source_track='',source_last_seen='',source_count=len(sources),candidate_indices='|'.join(map(str,candidates)),tentative_birth_ids='|'.join(map(str,tentative)),max_target_prior='',max_target_reward='',chosen_det='',chosen_GT='',evidence='')
   if event['covering_output']=='True':result.update(category='covering_output_CLEAR_competition',evidence='A covering output exists but CLEAR left target GT unmatched;see covering_output_losses.csv')
   elif not sources:
    result.update(category='tentative_birth_waits_confirmation' if tentative else 'source_not_reliably_identifiable',evidence='High box creates unconfirmed track with no output' if tentative else 'No pre-frame track has two recent unambiguous GT-IoU owners equal to target;not assigned a stronger cause')
   elif len(sources)>1:result.update(category='multiple_plausible_source_tracks',evidence='More than one pre-frame track has same two-observation GT anchor')
   else:
    t=sources[0];tid=t['id'];result.update(source_track=tid,source_last_seen=t['last_seen']);elapsed=f-t['last_seen'];used=[e for e in state['events'] if e['track_id']==tid and e['stage']!='birth'];stages=[]
    for stage in state['stages']:
     ids=[u['id'] for u in stage['tracks']]
     if tid in ids:stages.append((stage,ids.index(tid)))
    if f-t['last_seen']-1>(int(fps) if t['confirmed'] else 0):result.update(category='source_lifecycle_expiry',evidence='Pre-frame source fails original max_missed retention rule')
    elif used:
     chosen=int(used[0]['det_index']);who=owner(f,d[chosen,:4].tolist());result.update(category='selected_other_GT_detection' if who is not None and who!=identity else 'selected_ambiguous_or_unowned_detection',chosen_det=chosen,chosen_GT='' if who is None else who,evidence='Original replay updated source using a different detection;GT owner evaluated only offline')
    elif not t['confirmed']:result.update(category='tentative_confirmation_unresolved',evidence='Source not confirmed;confirmation uses high-score IoU branch,not neural low-score branch')
    else:
     allowed_edges=[];offered=False
     for stage,row in stages:
      for det in candidates:
       if det not in stage['indices']:continue
       offered=True;j=stage['indices'].index(det)
       if stage['allowed'][row][j]:allowed_edges.append((float(stage['appearance_prior'][row][j]),float(stage['reward'][row][j]),stage['stage'],det))
     if allowed_edges:
      maxp=max(a[0] for a in allowed_edges);maxr=max(a[1] for a in allowed_edges);result.update(max_target_prior=maxp,max_target_reward=maxr)
      if maxr<=0:result.update(category='MLP_turns_positive_prior_nonpositive' if maxp>0 else 'joint_nonpositive_match_reward',evidence='Every gate-eligible target edge has final appearance+pair−no_match reward <=0,so original assign() cannot accept it')
      else:result.update(category='positive_edge_assignment_competition',evidence='Positive target edge exists;row/global stage competition or consumption requires further analysis')
     elif offered:result.update(category='motion_IoU_gate_excludes_target',evidence='Target cached box is in source stage candidates but all source→target edges fail fixed predicted-box IoU gate')
     elif all(d[k,4]<.6 for k in candidates) and elapsed>=3:result.update(category='low_score_gap_scope_excludes_source',evidence='Only low-score target boxes;source last observation >=3frames ago,while recovery allows elapsed2 only')
     elif tentative:result.update(category='tentative_birth_waits_confirmation',evidence='High box creates unconfirmed track;old source had no logged target edge')
     else:result.update(category='unresolved_stage_scope',evidence='No stronger single mechanism established from read-only stage snapshot')
   rows.append(result)
 write(OUT/'deep_loss_mechanisms.csv',rows)
 totals=collections.Counter(r['category'] for r in rows);by_scene={s:dict(collections.Counter(r['category'] for r in rows if r['sequence']==s)) for s in summary['deep_scenes']};contexts={}
 for m in METHODS:contexts[m]=dict(IDSW_by_context=dict(collections.Counter(r['context'] for r in switch_rows if r['method']==m)),Frag_same_ID=sum(r['same_track_ID'] for r in frag_rows if r['method']==m),Frag_changed_ID=sum(not r['same_track_ID'] for r in frag_rows if r['method']==m))
 result=dict(scope='All19 switch/fragment context;deep3scene firstseed loss mechanisms only,do not extrapolate',deep_seed=summary['deep_seed'],deep_scenes=summary['deep_scenes'],deep_loss_observations=len(rows),mechanism_counts=dict(totals),mechanisms_by_scene=by_scene,covering_loss_cases_allseeds=len(cover_rows),covering_cases_with_other_GT_assignment=sum(r['covering_assigned_to_other_GT']>0 for r in cover_rows),contexts=contexts,GT_source_anchor='Last2observed boxes must each overlap exactlyoneGT>=.5andbothGTIDsagree;ambiguous cases unresolved;operational IoU proxy,not manual semantic proof',not_causal_intervention=True)
 (OUT/'mechanism_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()

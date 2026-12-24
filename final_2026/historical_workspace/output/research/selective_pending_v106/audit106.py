"""Offline ownership and native relabel-switch audit; never changes policy."""
import common106 as c
import json,csv,collections,bisect,numpy as np
from features96 import Stream

def main(phase):
 p=c.verify();actions=json.loads((c.OUT/f'{phase}_actions.json').read_text());matches=list(csv.DictReader((c.OUT/f'tracking/{phase}/CLEAR_matches.csv').open()));native=collections.defaultdict(dict);past=collections.defaultdict(list);rawpast=collections.defaultdict(list)
 for r in matches:
  f=int(r['frame']);g=int(r['gt_id']);tid=int(r['track_id']);native[r['sequence'],r['variant']][f,g]=r;past[r['sequence'],r['variant'],g].append((f,tid))
  if r['variant']=='V82':rawpast[r['sequence'],g].append((f,tid))
 for rr in list(past.values())+list(rawpast.values()):rr.sort()
 details=[];semantics=collections.Counter();root=c.Path(p['training_GT_root']) if phase=='oof' else c.Path(c.a.a.V96.verify()['data_root'])/'train';owner=c.module('audit_owner105_'+phase,c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seqs=sorted({r['scene'] for r in actions})
 for seq in seqs:
  gt=np.loadtxt(root/seq/'gt/gt.txt',delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,int(gt[:,0].max())+1)}
  with np.load(c.a.a.cache(phase,seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  fps=next(i['info']['fps'] for i in c.a.a.a.inputs() if i['sequence']==seq) if phase=='oof' else 20.
  if phase=='external':
   import configparser
   cf=configparser.ConfigParser();cf.read(root/seq/'seqinfo.ini');fps=float(cf['Sequence']['frameRate'])
  stream=Stream(fps);initial={};af=collections.defaultdict(list)
  for a in actions:
   if a['scene']==seq:af[a['frame']].append(a)
  for fr,high in c.a.a.frames(phase,seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]]
   for q in stream.queries(fr,high,d,v):initial[q['new_ID']]=q
   stream.step(fr['events'],d,v)
   for a in af[f]:
    q=initial[a['new_ID']];cand=next(r for r in q['candidates'] if r['old_ID']==a['old_ID']);refs=[(r['frame'],r['det_index']) for r in stream.hist[a['new_ID']][-2:]];nw=[own(z) for z in refs];hw=[own(z) for z in cand['high_refs']];target=nw[0] if len(nw)==2 and nw[0] is not None and nw[0]==nw[1] else None;source=hw[0] if len(hw)==2 and hw[0] is not None and hw[0]==hw[1] else None;pp=rawpast[seq,target] if target is not None else [];ix=bisect.bisect_left(pp,(q['birth'],-1));prior=pp[ix-1] if ix else None
    newconflict=target is not None and any(own((z['frame'],z['det_index'])) not in [None,target] for z in stream.hist[a['new_ID']]);sourceconflict=source is not None and any(own(z) not in [None,source] for z in cand['recent_refs'])
    if target is None or source is None:label='unknown_or_mixed'
    elif newconflict:label='known_new_history_conflict'
    elif sourceconflict:label='known_source_history_conflict'
    elif target!=source:label='known_different_person'
    elif prior is None:label='same_person_no_verified_prior'
    elif a['old_ID']!=prior[1]:label='same_person_wrong_prior_rawID'
    else:label='same_person_prior_rawID'
    hit=[r for (ff,g),r in native[seq,a['method']].items() if ff==f and int(r['track_id'])==a['old_ID']];hit=hit[0] if hit else None;g=int(hit['gt_id']) if hit else None;hp=past[seq,a['method'],g] if g is not None else [];prev=[z for z in hp if z[0]<f];prev=prev[-1] if prev else None;sw=bool(hit and hit['IDSW']=='True');relabel=bool(sw and prev and prev[1]==a['new_ID']);before=[z for z in hp if z[0]<a['confirmation']];cycle_matches=[r for (ff,gg0),r in native[seq,a['method']].items() if gg0==g and a['confirmation']<=ff<f and int(r['track_id'])==a['new_ID'] and r['IDSW']=='True'];cycle=bool(relabel and before and before[-1][1]==a['old_ID'] and cycle_matches);details.append(dict(**a,semantic_label=label,new_refs=refs,new_owners=nw,source_high_refs=cand['high_refs'],source_high_owners=hw,prior_native_raw_match_before_birth=prior,native_GT=g,native_previous=prev,native_switch_at_commit=sw,published_rawID_to_oldID_switch=relabel,native_old_new_old_cycle=cycle));semantics[a['method'],label]+=1
 summaries=[]
 for method in sorted({a['method'] for a in actions}):
  rr=[r for r in details if r['method']==method];ages=[r['age'] for r in rr];summaries.append(dict(method=method,actions=len(rr),age_histogram=dict(collections.Counter(ages)),mean_commit_delay_frames=float(np.mean(ages)) if ages else None,max_commit_delay_frames=max(ages) if ages else None,native_switches_at_commit=sum(r['native_switch_at_commit'] for r in rr),published_rawID_to_oldID_switches=sum(r['published_rawID_to_oldID_switch'] for r in rr),native_old_new_old_cycles=sum(r['native_old_new_old_cycle'] for r in rr),same_person_prior_links_with_relabel_switch=sum(r['published_rawID_to_oldID_switch'] and r['semantic_label']=='same_person_prior_rawID' for r in rr),semantic_labels=dict(collections.Counter(r['semantic_label'] for r in rr))))
 c.save(c.OUT/f'{phase}_action_GT_audit.json',details);c.save(c.OUT/f'{phase}_latency_summary.json',summaries);print(json.dumps(summaries,indent=2))
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);main(q.parse_args().phase)

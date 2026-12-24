"""Training decisions or post-lock development semantics. No parameter changes."""
import common112 as c
import json,csv,pickle,numpy as np,torch,collections,bisect,configparser
from model110 import load,norm

def main(phase):
 p=c.verify();actions=json.loads((c.OUT/f'{phase}_actions.json').read_text());selection=json.loads((c.OUT/'selection.json').read_text()) if phase=='external' else None
 if selection:
  for seed in p['seeds']:
   if not selection[str(seed)]['enabled']:actions.extend(dict(r,method=f'selected_s{seed}',copied_from_V95_fallback=True) for r in actions.copy() if r['method']=='V95')
 idx={}
 if phase=='oof':
  rows=pickle.load((c.OUT/'identity_examples.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID'],r['candidate_IDs'][j]):dict(label='same_person_prior_rawID' if r['labels'][j]==1 else 'known_different_person' if r['reasons'][j]=='different_person' else r['reasons'][j],identity_label=int(r['labels'][j])) for r in rows for j in range(len(r['candidate_IDs']))}
 else:
  assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];from features96 import Stream
  root=c.Path(c.a.V96.verify()['data_root'])/'train';owner=c.module('owner110',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;matches=list(csv.DictReader((c.a.OUT/'tracking/external/CLEAR_matches.csv').open()));past=collections.defaultdict(list)
  for r in matches:
   if r['variant']=='V82':past[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
  for rr in past.values():rr.sort()
  for seq in p['selected']:
   gt=np.loadtxt(root/seq/'gt/gt.txt',delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,int(gt[:,0].max())+1)};cf=configparser.ConfigParser();cf.read(root/seq/'seqinfo.ini');stream=Stream(float(cf['Sequence']['frameRate']));memo={}
   with np.load(c.a.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   def own(ref):
    f,k=ref
    if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
    return memo[f,k]
   for fr,hi in c.a.frames('external',seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]]
    for q in stream.queries(fr,hi,d,v):
     nw=[own(z) for z in q['new_refs']];target=nw[0] if nw[0] is not None and nw[0]==nw[1] else None;rr=past[seq,target] if target is not None else [];ii=bisect.bisect_left(rr,(q['birth'],-1));prior=rr[ii-1] if ii else None
     for candidate in q['candidates']:
      hw=[own(z) for z in candidate['high_refs']];source=hw[0] if len(hw)==2 and hw[0] is not None and hw[0]==hw[1] else None;conflict=source is not None and any(own(z) not in [None,source] for z in candidate['recent_refs'])
      if target is None or source is None:label='unknown_or_mixed'
      elif conflict:label='known_source_history_conflict'
      elif target!=source:label='known_different_person'
      elif prior is None:label='same_person_no_verified_prior'
      elif candidate['old_ID']!=prior[1]:label='same_person_wrong_prior_rawID'
      else:label='same_person_prior_rawID'
      idx[seq,f,q['new_ID'],candidate['old_ID']]=dict(label=label,new_owners=nw,source_high_owners=hw,prior_native_raw_match_before_birth=prior)
    stream.step(fr['events'],d,v)
 details=[];key=lambda r:(r['scene'],r['frame'],r['new_ID'],r['old_ID'])
 for r in actions:details.append(dict(**r,semantic=idx[key(r)]))
 refs={ref:{key(r) for r in details if r['method']==ref and r['semantic']['label']=='same_person_prior_rawID'} for ref in ['V95','V108']};summaries=[]
 for method in sorted({r['method'] for r in details}):
  rr=[r for r in details if r['method']==method];actual={key(r) for r in rr};summaries.append(dict(method=method,accepted=len(rr),semantics=dict(collections.Counter(r['semantic']['label'] for r in rr)),V95_correct_reference=len(refs['V95']),V95_correct_actions_retained=len(actual&refs['V95']),V108_correct_reference=len(refs['V108']),V108_correct_actions_retained=len(actual&refs['V108']),wrong819_present=('dancetrack0023',819,86,77) in actual,ambiguous141_present=('dancetrack0027',141,12,11) in actual,correct1392_present=('dancetrack0023',1392,125,121) in actual))
 c.save(c.OUT/f'{phase}_action_GT_audit.json',details);c.save(c.OUT/f'{phase}_action_summary.json',summaries)
 if phase=='oof':
  data=pickle.load((c.OUT/'examples.pkl').open('rb'));normchecks=[]
  for seed in p['seeds']:
   for held in p['scenes']+[None]:
    path=c.OUT/'models'/f's{seed}'/('full.pt' if held is None else f'oof/{held}.pt');m,d=load(path);expected=norm([r for r in data if held is None or r['scene']!=held]);assert all(np.array_equal(a,b) for a,b in zip(expected,d['norm']));normchecks.append(dict(seed=seed,held_scene=held,fit_scenes_only=True))
  c.save(c.OUT/'normalization_checks.json',normchecks)
 print(json.dumps(summaries,indent=2));c.verify()
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',required=True,choices=['oof','external']);main(q.parse_args().phase)

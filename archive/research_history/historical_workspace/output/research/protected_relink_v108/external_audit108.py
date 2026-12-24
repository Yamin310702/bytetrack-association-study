"""Offline development diagnostics after model and setting locks. Never tunes."""
import common108 as c
import json,csv,numpy as np,torch,collections,bisect,configparser
from features96 import Stream
from decoder96 import Decoder
from model95 import load
p=c.verify();root=c.Path(c.V96.verify()['data_root'])/'train';assert not set(p['selected'])&set(p['excluded']);matches=list(csv.DictReader((c.OUT/'tracking/external/CLEAR_matches.csv').open()));past=collections.defaultdict(list)
for r in matches:
 if r['variant']=='V82':past[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
for rr in past.values():rr.sort()
owner=c.module('owner108',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;new=json.loads((c.OUT/'external_actions.json').read_text());details=[];oldactions=[];refs={r['seed']:load(r['path'])[0] for r in p['teacher_models']};bias={r['seed']:r['bias'] for r in p['teacher_models']};torch.set_num_threads(1)
for seq in p['selected']:
 gt=np.loadtxt(root/seq/'gt/gt.txt',delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,int(gt[:,0].max())+1)};cf=configparser.ConfigParser();cf.read(root/seq/'seqinfo.ini');stream=Stream(float(cf['Sequence']['frameRate']));decoder=Decoder(refs,bias);queries={};memo={}
 with np.load(c.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
 def own(ref):
  f,k=ref
  if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
  return memo[f,k]
 for fr,high in c.frames('external',seq):
  f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qq=stream.queries(fr,high,d,v)
  for q in qq:queries[f,q['new_ID']]=q
  decoder.apply(f,raw,qq);stream.step(fr['events'],d,v)
 actions=[dict(scene=seq,method=f'V95_s{r["seed"]}',**r) for r in decoder.actions];oldactions+=actions;actions +=[r for r in new if r['scene']==seq]
 for a in actions:
  q=queries[a['frame'],a['new_ID']];cand=next(x for x in q['candidates'] if x['old_ID']==a['old_ID']);nw=[own(z) for z in q['new_refs']];hw=[own(z) for z in cand['high_refs']];target=nw[0] if len(nw)==2 and nw[0] is not None and nw[0]==nw[1] else None;source=hw[0] if len(hw)==2 and hw[0] is not None and hw[0]==hw[1] else None;conflict=source is not None and any(own(z) not in [None,source] for z in cand['recent_refs']);rr=past[seq,target] if target is not None else [];ix=bisect.bisect_left(rr,(q['birth'],-1));prior=rr[ix-1] if ix else None
  if target is None or source is None:label='unknown_or_mixed'
  elif conflict:label='known_source_history_conflict'
  elif source!=target:label='known_different_person'
  elif prior is None:label='same_person_no_verified_prior'
  elif a['old_ID']!=prior[1]:label='same_person_wrong_prior_rawID'
  else:label='same_person_prior_rawID'
  details.append(dict(**a,semantic_label=label,new_refs=q['new_refs'],new_owners=nw,source_high_refs=cand['high_refs'],source_high_owners=hw,prior_native_raw_match_before_birth=prior))
c.save(c.OUT/'external_V95_actions.json',oldactions);c.save(c.OUT/'external_action_GT_audit.json',details);summaries=[]
key=lambda r:(r['scene'],r['frame'],r['new_ID'],r['old_ID'])
for method in sorted({r['method'] for r in details}):
 rr=[r for r in details if r['method']==method];seed=int(method.split('_s')[1]);ref=[r for r in details if r['method']==f'V95_s{seed}'];actual={key(r) for r in rr};safe={key(r) for r in ref if r['semantic_label']=='same_person_prior_rawID'};wrong={key(r) for r in ref if r['semantic_label']=='known_different_person'};summaries.append(dict(method=method,accepted=len(rr),semantics=dict(collections.Counter(r['semantic_label'] for r in rr)),V95_correct_links=len(safe),same_correct_decisions_retained=len(safe&actual),V95_wrong_person_links=len(wrong),same_wrong_person_decisions_rejected=len(wrong-actual)))
c.save(c.OUT/'external_action_summary.json',summaries)
# Preserve both introduced and removed native events, not only net totals.
switches=[]
for seed in p['seeds']:
 for seq in p['selected']:
  get=lambda name:{(int(r['frame']),int(r['gt_id'])):int(r['track_id']) for r in matches if r['sequence']==seq and r['variant']==name and r['IDSW']=='True'}
  a=get(f'V95_s{seed}');b=get(f'raw_s{seed}')
  for status,keys,src in [('introduced',b.keys()-a.keys(),b),('removed',a.keys()-b.keys(),a)]:
   for f,g in sorted(keys):switches.append(dict(seed=seed,scene=seq,status=status,frame=f,GT=g,track_ID=src[f,g]))
c.write(c.OUT/'external_switch_changes.csv',switches);print(json.dumps(summaries,indent=2));c.verify()

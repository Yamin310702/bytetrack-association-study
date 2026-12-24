"""TRAIN-only real later observations; runtime still first confirmation, no future feature use."""
import common112 as c
import json,csv,pickle,collections,bisect,hashlib
import numpy as np,torch
from features96 import Stream
from features110 import build
from model95 import load as load95
from model108 import load as load108
from decoder96 import Decoder,export
import sys
sys.path.insert(0,str(c.ROOT/'delayed_rivalry_v105'))
from pending105 import Pending,register

def main():
 p=c.verify();assert not (c.OUT/'temporal_collection_complete.json').exists();assert not (c.OUT/'training_started.json').exists();before=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==before['sha256'];owner=c.module('temporal112_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;matches=list(csv.DictReader((c.OUT/'tracking/mining/CLEAR_matches.csv').open()));past=collections.defaultdict(list)
 for r in matches:
  if r['variant']=='V82':past[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in past.values():rr.sort()
 identities=pickle.load((c.OUT/'identity_examples.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in identities};ref=load95(p['reference']['path'])[0];m=load108(c.base_path('external','unused'))[0];torch.set_num_threads(1);extras=[];correct=[]
 # Reproduce frozen first-confirmation controls; later hypothetical views never change them.
 for inp in p['new_inputs']:
  seq=inp['sequence'];N=p['train_end'][seq];fps=inp['info']['fps'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};memo={};stream=Stream(fps);pending=Pending(fps);ds={'V95':Decoder({c.BASE:ref},{c.BASE:p['reference']['bias']}),'V108':Decoder({c.BASE:m},{c.BASE:0})};outputs={name:[] for name in ds};stored=[]
  with np.load(c.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  def own(r):
   f,k=r
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for fr,hi in c.frames('oof',seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);natural=stream.queries(fr,hi,d,v);pending.add(register(natural,stream))
   for name,de in ds.items():outputs[name].extend(export(de.apply(f,raw,natural)[c.BASE]))
   cohort=pending.build(fr,hi,d,v,stream);qviews=[];meta=[];predids=set(hi['ids']) if hi else set()
   for q in cohort:
    history=stream.hist[q['new_ID']]+[dict(frame=e['frame'],det_index=e['det_index'],score=float(d[e['det_index'],4])) for e in fr['events'] if e['track_id']==q['new_ID']]
    if len(history)<2 or any(h['score']<.6 for h in history[-2:]):continue
    # Only use current/past images for features. Labels may inspect GT histories offline.
    cand=[dict(r,allowed=bool(r['allowed'] and r['old_ID'] in predids)) for r in q['candidates']];qq=dict(q,candidates=cand,pair=q['pair'][:,:26].copy(),query=q['query'][:12].copy());qq['allowed']=np.array([r['allowed'] for r in cand],bool);qviews.append(qq);meta.append((q,history))
   if qviews:
    sources=sorted({r['old_ID'] for q in qviews for r in q['candidates']})
    for name,de in ds.items():
     al=de.aliases[c.BASE];values=set(al.values());allowed=np.zeros((len(qviews),len(sources)),bool)
     for i,q in enumerate(qviews):
      for r in q['candidates']:allowed[i,sources.index(r['old_ID'])]=r['allowed'] and q['new_ID'] not in al and q['new_ID'] not in values and r['old_ID'] not in al and r['old_ID'] not in values
     aug=build(qviews,sources,allowed,al,m)
     for q,(original,history),x in zip(qviews,meta,aug):
      if not 1<=q['age']<=3:continue
      nw=[own(z) for z in q['new_refs']];target=nw[0] if len(nw)==2 and nw[0] is not None and nw[0]==nw[1] else None;historyowners=[own((h['frame'],h['det_index'])) for h in history];newconflict=target is not None and any(z is not None and z!=target for z in historyowners);pp=past[seq,target] if target is not None else [];i=bisect.bisect_left(pp,(q['birth'],-1));prior=pp[i-1][1] if i else None;labels=[];reasons=[]
      for r in q['candidates']:
       hh=[own(z) for z in r['high_refs']];source=hh[0] if len(hh)==2 and hh[0] is not None and hh[0]==hh[1] else None;conflict=source is not None and any(own(z) not in [None,source] for z in r['recent_refs'])
       if not r['allowed']:y=0;reason='structural_unsafe_action'
       elif target is None or source is None:y=-1;reason='unknown_identity'
       elif newconflict:y=0;reason='known_new_history_conflict'
       elif conflict:y=0;reason='known_source_identity_conflict'
       elif source!=target:y=0;reason='different_person'
       elif prior is None:y=-1;reason='no_verified_prior_ID'
       elif r['old_ID']!=prior:y=0;reason='same_person_different_prior_ID'
       else:y=1;reason='verified_prior_relink'
       labels.append(y);reasons.append(reason)
      identity=dict(scene=seq,frame=f,new_ID=q['new_ID'],birth=q['birth'],case=f'{seq}:{f}:{q["new_ID"]}',labels=np.array(labels,np.int64),reasons=reasons,candidate_IDs=[r['old_ID'] for r in q['candidates']],target_GT=target,new_refs=q['new_refs'],source_refs=[r['high_refs'] for r in q['candidates']]);stored.append((identity,x,name,q['age'],q['confirmation']))
   pending.finish(f,[]);stream.step(fr['events'],d,v)
  for name in ds:assert np.array_equal(np.array(outputs[name]),np.loadtxt(c.reference_predictions('oof',seq,name),delimiter=',',ndmin=2))
  correct=[]
  for r in ds['V95'].actions:
   old=idx[seq,r['frame'],r['new_ID']];j=old['candidate_IDs'].index(r['old_ID'])
   if old['labels'][j]==1:correct.append(r)
  seen_identity=set()
  for r,x,name,age,confirmation in stored:
   key=(r['scene'],r['frame'],r['new_ID'])
   if key not in seen_identity:identities.append(r);seen_identity.add(key)
   labels=r['labels'].copy();risks=[];weights=np.ones(len(labels),np.float32)
   for j,old in enumerate(r['candidate_IDs']):
    future=[dict(frame=v['frame'],new_ID=v['new_ID'],old_ID=v['old_ID']) for v in correct if v['frame']>r['frame'] and {r['new_ID'],old}&{v['new_ID'],v['old_ID']}];risk=bool(x['eligible'][j] and future);risks.append(future if risk else [])
    if risk:labels[j]=0;weights[j]=4
    elif labels[j]==0 and ((-1<=x['pair'][j,26]<=0) or x['pair'][j,27]>0):weights[j]=2
   extras.append(dict(scene=seq,frame=r['frame'],new_ID=r['new_ID'],case=r['case'],pair=x['pair'],query=x['query'],allowed=x['allowed'],eligible=x['eligible'],labels=labels,identity_labels=r['labels'],identity_reasons=r['reasons'],weights=weights,future_preservation_risks=risks,candidate_IDs=r['candidate_IDs'],new_refs=r['new_refs'],source_refs=r['source_refs'],provenance=[name+f':temporal_age{age}'],temporal_age=age,original_confirmation=confirmation))
  print('TEMPORAL TRAIN VIEWS',seq,'raw',len(stored),flush=True)
 unique={}
 for r in extras:
  h=hashlib.sha256()
  for k in ['pair','query','allowed','eligible','labels','weights']:h.update(r[k].tobytes())
  key=(r['case'],tuple(r['candidate_IDs']),h.hexdigest())
  if key in unique:unique[key]['provenance'].extend(r['provenance'])
  else:unique[key]=r
 old=pickle.load((c.OUT/'examples.pkl').open('rb'));rows=old+list(unique.values());c.OUT.joinpath('examples_before_temporal.pkl').write_bytes((c.OUT/'examples.pkl').read_bytes());c.OUT.joinpath('identity_examples_before_temporal.pkl').write_bytes((c.OUT/'identity_examples.pkl').read_bytes());c.save(c.OUT/'data_lock_before_temporal.json',before)
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(rows,h,pickle.HIGHEST_PROTOCOL)
 with (c.OUT/'identity_examples.pkl').open('wb') as h:pickle.dump(identities,h,pickle.HIGHEST_PROTOCOL)
 counts=dict(before['counts']);counts.update(deduplicated_view_rows=len(rows),natural_view_rows=len(old),temporal_added_views=len(unique));positive={r['case'] for r in rows if ((r['labels']==1)&r['eligible']).any()};episodes={(r['scene'],r['original_confirmation'] if r.get('temporal_age',0)>0 else r['frame'],r['new_ID']) for r in rows if ((r['labels']==1)&r['eligible']).any()};counts.update(safe_override_unique_queries=len(positive),safe_override_underlying_episodes=len(episodes),safe_positive_views=sum(int(((r['labels']==1)&r['eligible']).sum()) for r in rows),negative_override_views=sum(int(((r['labels']==0)&r['eligible']).sum()) for r in rows),unknown_override_views=sum(int(((r['labels']<0)&r['eligible']).sum()) for r in rows));per=[]
 for seq in p['scenes']:
  rr=[r for r in rows if r['scene']==seq];positives=[r for r in rr if ((r['labels']==1)&r['eligible']).any()];per.append(dict(scene=seq,frames=p['train_end'][seq],safe_override_queries=len({r['case'] for r in positives}),safe_override_episodes=len({(r.get('original_confirmation',r['frame']),r['new_ID']) for r in positives}),safe_positive_views=sum(int(((r['labels']==1)&r['eligible']).sum()) for r in rr),negative_override_views=sum(int(((r['labels']==0)&r['eligible']).sum()) for r in rr),unknown_override_views=sum(int(((r['labels']<0)&r['eligible']).sum()) for r in rr)))
 lock=dict(before);lock.update(sha256=c.sha(c.OUT/'examples.pkl'),identity_sha256=c.sha(c.OUT/'identity_examples.pkl'),counts=counts,per_scene=per,temporal_training_only=True,all_initial_views_retained_exact=True,epoch_validation_uses_initial_views_only=True);c.save(c.OUT/'data_lock.json',lock);c.save(c.OUT/'temporal_collection_complete.json',dict(before_data_sha256=before['sha256'],after_data_sha256=lock['sha256'],added_views=len(unique),underlying_positive_episodes=len(episodes),no_runtime_waiting_or_past_rewrites=True,all_frozen_first_confirmation_control_predictions_exact=True));print(json.dumps(counts,indent=2));c.verify()
if __name__=='__main__':main()

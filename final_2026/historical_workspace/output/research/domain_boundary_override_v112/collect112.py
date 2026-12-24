"""Additional natural training queries; exact V110 rows retained, no new GT labels from DanceTrack."""
import common112 as c
import pickle,json,csv,numpy as np,torch,inspect,collections,hashlib,bisect
from features96 import Stream
from features110 import build,PAIR_NAMES,QUERY_NAMES
from model95 import load as load95
from model108 import load as load108
import decoder96 as de

def main():
 p=c.verify();assert not (c.OUT/'data_lock.json').exists();done=json.loads((c.OUT/'mining_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['predictions']);owner=c.module('v111_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;matches=list(csv.DictReader((c.OUT/'tracking/mining/CLEAR_matches.csv').open()));past=collections.defaultdict(list)
 for r in matches:
  if r['variant']=='V82':past[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in past.values():rr.sort()
 identities=pickle.load((c.parent.OUT/'identity_examples.pkl').open('rb'));newid=[]
 # Labels added only after all four fresh causal prediction streams are locked.
 for inp in p['new_inputs']:
  seq=inp['sequence'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);N=p['train_end'][seq];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};stream=Stream(inp['info']['fps']);memo={}
  with np.load(c.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for fr,hi in c.frames('oof',seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]]
   for q in stream.queries(fr,hi,d,v):
    nw=[own(z) for z in q['new_refs']];target=nw[0] if nw[0] is not None and nw[0]==nw[1] else None;rr=past[seq,target] if target is not None else [];i=bisect.bisect_left(rr,(q['birth'],-1));prior=rr[i-1][1] if i else None;labels=[];reasons=[]
    for cand in q['candidates']:
     hw=[own(z) for z in cand['high_refs']];source=hw[0] if len(hw)==2 and hw[0] is not None and hw[0]==hw[1] else None;conflict=source is not None and any(own(z) not in [None,source] for z in cand['recent_refs'])
     if not cand['allowed']:y=0;reason='structural_unsafe_action'
     elif target is None or source is None:y=-1;reason='unknown_identity'
     elif conflict:y=0;reason='known_source_identity_conflict'
     elif target!=source:y=0;reason='different_person'
     elif prior is None:y=-1;reason='no_verified_prior_ID'
     elif cand['old_ID']!=prior:y=0;reason='same_person_different_prior_ID'
     else:y=1;reason='verified_prior_relink'
     labels.append(y);reasons.append(reason)
    labels=np.array(labels,np.int64);allowed=q['allowed'];newid.append(dict(scene=seq,frame=f,new_ID=q['new_ID'],case=f'{seq}:{f}:{q["new_ID"]}',pair=q['pair'],query=q['query'],allowed=allowed,labels=labels,reasons=reasons,candidate_IDs=[r['old_ID'] for r in q['candidates']],new_refs=q['new_refs'],source_refs=[r['high_refs'] for r in q['candidates']],target_GT=target,prior_ID=prior))
   stream.step(fr['events'],d,v)
  print('NEW IDENTITY LABELS',seq,'queries',sum(r['scene']==seq for r in newid),flush=True)
 identities+=newid;idx={(r['scene'],r['frame'],r['new_ID']):r for r in identities};teacher=load95(p['reference']['path'])[0];m=load108(c.base_path('external','unused'))[0];torch.set_num_threads(1);original=de.assign;ctx={};correct=[]
 # Lock actual GT-verified V95 first-pass decisions before deriving preservation-intent labels.
 for inp in p['new_inputs']:
  seq=inp['sequence'];st=Stream(inp['info']['fps']);decoder=de.Decoder({c.BASE:teacher},{c.BASE:p['reference']['bias']})
  with np.load(c.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  for fr,hi in c.frames('oof',seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];q=st.queries(fr,hi,d,v);decoder.apply(f,np.asarray(fr['outputs']).reshape(-1,7),q);st.step(fr['events'],d,v)
  for r in decoder.actions:
   rr=idx[seq,r['frame'],r['new_ID']];j=rr['candidate_IDs'].index(r['old_ID'])
   if rr['labels'][j]==1:correct.append(dict(scene=seq,frame=r['frame'],new_ID=r['new_ID'],old_ID=r['old_ID']))
 newviews=[]
 def hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];aug=build(qs,loc['sources'],allowed,loc['al'],m)
  for q,x in zip(qs,aug):
   r=idx[ctx['seq'],ctx['frame'],q['new_ID']];labels=r['labels'].copy();risks=[];weights=np.ones(len(labels),np.float32)
   for j,old in enumerate(r['candidate_IDs']):
    future=[dict(frame=v['frame'],new_ID=v['new_ID'],old_ID=v['old_ID']) for v in correct if v['scene']==ctx['seq'] and v['frame']>ctx['frame'] and {q['new_ID'],old}&{v['new_ID'],v['old_ID']}];risk=bool(x['eligible'][j] and future);risks.append(future if risk else [])
    if risk:labels[j]=0;weights[j]=4
    elif labels[j]==0 and ((-1<=x['pair'][j,26]<=0) or x['pair'][j,27]>0):weights[j]=2
   newviews.append(dict(scene=ctx['seq'],frame=ctx['frame'],new_ID=q['new_ID'],case=r['case'],pair=x['pair'],query=x['query'],allowed=x['allowed'],eligible=x['eligible'],labels=labels,identity_labels=r['labels'],identity_reasons=r['reasons'],weights=weights,future_preservation_risks=risks,candidate_IDs=r['candidate_IDs'],new_refs=r['new_refs'],source_refs=r['source_refs'],provenance=[ctx['name']]))
  return original(reward,allowed)
 de.assign=hook
 try:
  for inp in p['new_inputs']:
   seq=inp['sequence'];st=Stream(inp['info']['fps']);ds={'V95':de.Decoder({c.BASE:teacher},{c.BASE:p['reference']['bias']}),'V108':de.Decoder({c.BASE:m},{c.BASE:0})};pred={name:[] for name in ds}
   with np.load(c.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,hi in c.frames('oof',seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];qs=st.queries(fr,hi,d,v);raw=np.asarray(fr['outputs']).reshape(-1,7)
    for name,decoder in ds.items():ctx.update(seq=seq,frame=f,name=name);pred[name].extend(de.export(decoder.apply(f,raw,qs)[c.BASE]))
    st.step(fr['events'],d,v)
   for name in ds:assert np.array_equal(np.array(pred[name]),np.loadtxt(c.reference_predictions('oof',seq,name),delimiter=',',ndmin=2))
   print('NEW ALIAS MINING',seq,flush=True)
 finally:de.assign=original
 unique={}
 for r in newviews:
  h=hashlib.sha256()
  for k in ['pair','query','allowed','eligible','labels','weights']:h.update(r[k].tobytes())
  key=(r['case'],tuple(r['candidate_IDs']),h.hexdigest())
  if key in unique:unique[key]['provenance'].extend(r['provenance'])
  else:unique[key]=r
 old=pickle.load((c.parent.OUT/'examples.pkl').open('rb'));rows=old+list(unique.values());assert len(old)==853
 for r in old:assert r['scene'] in c.OLD
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(rows,h,pickle.HIGHEST_PROTOCOL)
 with (c.OUT/'identity_examples.pkl').open('wb') as h:pickle.dump(identities,h,pickle.HIGHEST_PROTOCOL)
 pairs=[]
 for r in rows:
  for j,oldid in enumerate(r['candidate_IDs']):pairs.append(dict(scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],old_ID=oldid,identity_label=int(r['identity_labels'][j]),identity_reason=r['identity_reasons'][j],action_label=int(r['labels'][j]),eligible_override=bool(r['eligible'][j]),allowed=bool(r['allowed'][j]),future_preservation_intent=bool(r['future_preservation_risks'][j]),weight=float(r['weights'][j]),provenance='|'.join(r['provenance'])))
 c.write(c.OUT/'training_pairs.csv',pairs);per=[]
 for seq in p['scenes']:
  pp=[x for x in pairs if x['scene']==seq];per.append(dict(scene=seq,frames=p['train_end'][seq],confirmation_queries=len({(r['frame'],r['new_ID']) for r in pp}),safe_override_queries=len({(r['frame'],r['new_ID']) for r in pp if r['eligible_override'] and r['action_label']==1}),safe_positive_views=sum(r['eligible_override'] and r['action_label']==1 for r in pp),negative_override_views=sum(r['eligible_override'] and r['action_label']==0 for r in pp),unknown_override_views=sum(r['eligible_override'] and r['action_label']<0 for r in pp)))
 counts=dict(unique_frames=sum(p['train_end'].values()),confirmation_queries=len({r['case'] for r in rows}),deduplicated_view_rows=len(rows),old_view_rows_retained=len(old),new_view_rows=len(unique),new_raw_views=len(newviews),safe_override_unique_queries=sum(r['safe_override_queries'] for r in per),safe_positive_views=sum(r['safe_positive_views'] for r in per),negative_override_views=sum(r['negative_override_views'] for r in per),unknown_override_views=sum(r['unknown_override_views'] for r in per));c.save(c.OUT/'data_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl'),identity_sha256=c.sha(c.OUT/'identity_examples.pkl'),counts=counts,per_scene=per,all853_legacy_rows_retained_exact=True,pair_names=PAIR_NAMES,query_names=QUERY_NAMES));print(json.dumps(counts,indent=2));c.verify()
if __name__=='__main__':main()

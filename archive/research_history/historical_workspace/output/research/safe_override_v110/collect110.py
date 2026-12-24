import common110 as c
import pickle,json,csv,numpy as np,torch,inspect,collections,hashlib
from features96 import Stream
from features110 import build,PAIR_NAMES,QUERY_NAMES
from model95 import load as load95
from model108 import load as load108
import decoder96 as de

def main():
 p=c.verify();assert not (c.OUT/'data_lock.json').exists();source=pickle.load((c.a.OUT/'examples.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in source};correct=[r for r in csv.DictReader((c.a.OUT/'training_action_semantics.csv').open()) if r['method']==f'V95_s{p["base_seed"]}' and r['label']=='1'];teacher=load95(p['reference']['path'])[0];torch.set_num_threads(1);original=de.assign;ctx={};rows=[];checks=[]
 def hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];src=loc['sources'];aug=build(qs,src,allowed,loc['al'],ctx['m'])
  for q,x in zip(qs,aug):
   r=idx[ctx['seq'],ctx['frame'],q['new_ID']];labels=r['labels'].copy();risks=[];weights=np.ones(len(labels),np.float32)
   for j,old in enumerate(r['candidate_IDs']):
    future=[dict(frame=int(v['frame']),new_ID=int(v['new_ID']),old_ID=int(v['old_ID'])) for v in correct if v['scene']==ctx['seq'] and int(v['frame'])>ctx['frame'] and {q['new_ID'],old}&{int(v['new_ID']),int(v['old_ID'])}]
    risk=bool(x['eligible'][j] and future);risks.append(future if risk else [])
    if risk:labels[j]=0;weights[j]=4
    elif labels[j]==0 and ((-1<=x['pair'][j,26]<=0) or x['pair'][j,27]>0):weights[j]=2
   rows.append(dict(scene=ctx['seq'],frame=ctx['frame'],new_ID=q['new_ID'],case=r['case'],pair=x['pair'],query=x['query'],allowed=x['allowed'],eligible=x['eligible'],labels=labels,identity_labels=r['labels'],identity_reasons=r['reasons'],weights=weights,future_preservation_risks=risks,candidate_IDs=r['candidate_IDs'],new_refs=r['new_refs'],source_refs=r['source_refs'],provenance=[ctx['name']]))
  return original(reward,allowed)
 de.assign=hook
 try:
  for inp in c.a.a.inputs():
   seq=inp['sequence'];m=load108(c.a.OUT/'models'/f's{p["base_seed"]}/oof/{seq}.pt')[0];ds={'V95':de.Decoder({c.BASE:teacher},{c.BASE:p['reference']['bias']}),'V108':de.Decoder({c.BASE:m},{c.BASE:0})};st=Stream(inp['info']['fps']);pred={name:[] for name in ds}
   with np.load(c.a.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,hi in c.a.frames('oof',seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=st.queries(fr,hi,d,v)
    for name,decoder in ds.items():ctx.update(seq=seq,frame=f,name=name,m=m);pred[name].extend(de.export(decoder.apply(f,raw,qs)[c.BASE]))
    st.step(fr['events'],d,v)
   for name,var in [('V95',f'V95_s{c.BASE}'),('V108',f'new_s{c.BASE}_b0')]:assert np.array_equal(np.array(pred[name]),np.loadtxt(c.a.OUT/f'tracking/oof/MOT17/trackers/{var}/data/{seq}.txt',delimiter=',',ndmin=2))
   checks.append(dict(scene=seq,frames=f,V95_V108_controls_exact=True));print('COLLECT',seq,'views',sum(r['scene']==seq for r in rows),flush=True)
 finally:de.assign=original
 unique={}
 for r in rows:
  h=hashlib.sha256()
  for k in ['pair','query','allowed','eligible','labels','weights']:h.update(r[k].tobytes())
  key=(r['case'],tuple(r['candidate_IDs']),h.hexdigest())
  if key in unique:unique[key]['provenance'].extend(r['provenance'])
  else:unique[key]=r
 result=list(unique.values());c.OUT.mkdir(exist_ok=True)
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(result,h,pickle.HIGHEST_PROTOCOL)
 pairs=[]
 for r in result:
  for j,old in enumerate(r['candidate_IDs']):pairs.append(dict(scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],old_ID=old,identity_label=int(r['identity_labels'][j]),identity_reason=r['identity_reasons'][j],action_label=int(r['labels'][j]),eligible_override=bool(r['eligible'][j]),allowed=bool(r['allowed'][j]),future_protection_intent=bool(r['future_preservation_risks'][j]),weight=float(r['weights'][j]),provenance='|'.join(r['provenance'])))
 c.write(c.OUT/'training_pairs.csv',pairs);counts=dict(unique_frames=sum(p['train_end'].values()),unique_confirmation_queries=len({r['case'] for r in result}),raw_view_rows=len(rows),deduplicated_view_rows=len(result),eligible_override_pairs=sum(x['eligible_override'] for x in pairs),known_safe_override_pairs=sum(x['eligible_override'] and x['action_label']==1 for x in pairs),unique_safe_override_queries=len({(x['scene'],x['frame'],x['new_ID']) for x in pairs if x['eligible_override'] and x['action_label']==1}),known_negative_override_pairs=sum(x['eligible_override'] and x['action_label']==0 for x in pairs),unknown_override_pairs=sum(x['eligible_override'] and x['action_label']<0 for x in pairs),protected_future_intent_pairs=sum(x['future_protection_intent'] for x in pairs),identity_unknown_with_intent_label=sum(x['identity_label']<0 and x['future_protection_intent'] for x in pairs),all_allowed_positive_pairs_for_auxiliary=sum(x['allowed'] and x['action_label']==1 for x in pairs))
 c.save(c.OUT/'data_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl'),pair_names=PAIR_NAMES,query_names=QUERY_NAMES,counts=counts,checks=checks,identity_unknowns_not_relabelled_as_different_people=True));print(json.dumps(counts,indent=2));c.verify()
if __name__=='__main__':main()

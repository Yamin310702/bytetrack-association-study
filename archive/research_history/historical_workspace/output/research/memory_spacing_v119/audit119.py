"""TRAIN-only availability audit; real FPS preserved, minimum two real samples unchanged."""
import common119 as c
import numpy as np,json,pickle,collections
from features96 import Stream
from bank114 import Bank as OriginalBank
from bank119 import Bank
from read116 import ReadFlags
p=c.verify();assert not(c.OUT/'audit_started.json').exists();c.save(c.OUT/'audit_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json')));source=pickle.load((c.parent.OUT/'natural.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in source};owner=c.module('owner119',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;counts=collections.Counter();cases=[];per=[];special=[];golden_queries=0;priorcases={(r['scene'],r['frame'],r['new_ID']):r for r in json.loads((c.previous.OUT/'positive_cases.json').read_text())};priorper={r['scene']:r for r in json.loads((c.previous.OUT/'audit_complete.json').read_text())['per_scene']}
for inp in c.parent.parent.inputs():
 seq=inp['sequence'];fps=inp['info']['fps'];spec=next(x for x in p['inputs'] if x['scene']==seq)
 with np.load(spec['cache']) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
 gg=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt={f:gg[gg[:,0]==f] for f in range(1,spec['frames']+1)};memo={};st=Stream(fps);banks={'original':OriginalBank(fps,8,1.),'spacing1':Bank(fps,8,1.,minimum_spacing=1)};shadow=Bank(fps,8,1.);read=ReadFlags();n=0
 def own(ref):
  f,k=ref
  if (f,k) not in memo:
   v=owner(dd[off[f-1]+k,:4],gt[f]);memo[f,k]=-1 if v is None else int(v)
  return memo[f,k]
 for fr,hi in c.parent.parent.frames(seq):
  f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];qs=st.queries(fr,hi,d,v);ctx={k:read.enrich(qs,st,b,d,v,f) for k,b in banks.items()};gold=read.enrich(qs,st,shadow,d,v,f)
  for qi,q in enumerate(qs):
   r=idx[seq,f,q['new_ID']];assert np.array_equal(q['pair'],r['pair']) and np.array_equal(q['query'],r['query']);assert [z['old_ID'] for z in q['candidates']]==r['candidate_IDs'];om=ctx['original'][qi]['mask'].any(1);nm=ctx['spacing1'][qi]['mask'].any(1);n+=1
   for key in ['memory','meta','mask','current']:assert np.array_equal(ctx['original'][qi][key],gold[qi][key]),(seq,f,key)
   golden_queries+=1
   for j in np.flatnonzero(r['allowed']):
    kind='verified_positive' if r['labels'][j]==1 else 'known_negative' if r['labels'][j]==0 else 'unknown';counts['eligible_'+kind]+=1;counts['old_ready_'+kind]+=int(om[j]);counts['new_ready_'+kind]+=int(nm[j]);counts['newly_ready_'+kind]+=int(nm[j] and not om[j]);counts['lost_ready_'+kind]+=int(om[j] and not nm[j])
   js=np.flatnonzero((r['labels']==1)&r['allowed'])
   if len(js):
    j=int(js[0]);tid=r['candidate_IDs'][j];row=dict(scene=seq,frame=f,new_ID=q['new_ID'],old_ID=tid,target_GT=int(r['target_GT']),old_ready=bool(om[j]),new_ready=bool(nm[j]));target=int(r['target_GT'])
    for arm,b in banks.items():
     hh=sorted(b.entries.get(tid,[]),key=lambda x:x['frame']);refs=[(x['frame'],x['det_index']) for x in hh];assert len(refs)==len(set(refs));who=[own(z) for z in refs];row[arm]=dict(count=len(hh),refs=refs,GT_owners=who,same_person_slots=sum(w>=0 and target>=0 and w==target for w in who),known_different_slots=sum(w>=0 and w!=target for w in who),unknown_slots=sum(w<0 for w in who),reader_meta=ctx[arm][qi]['meta'][j,ctx[arm][qi]['mask'][j]].tolist())
    old=priorcases[seq,f,q['new_ID']];assert row['old_ready']==old['new_ready'];assert row['original']['refs']==[tuple(x) for x in old['relaxed']['refs']];assert row['original']['GT_owners']==old['relaxed']['GT_owners'];cases.append(row)
  pending=[]
  if seq=='MOT17-13-FRCNN' and f in [359,360]:
   ev=next(x for x in fr['events'] if x['track_id']==179);k=ev['det_index']
   for arm,b in banks.items():
    ok,qual,ov=b.quality(d);hh=b.entries.get(179,[]);last=max((x['frame'] for x in hh),default=None);spacing=b.minimum_spacing if isinstance(b,Bank) else max(1,round(.1*fps));reason='quality_rejected' if not ok[k] else 'spacing_rejected' if last is not None and f-last<spacing else 'accepted';pending.append(dict(arm=arm,scene=seq,frame=f,track_id=179,det_index=k,stage=ev['stage'],fps=b.fps,overlap=float(ov[k]),quality=float(qual[k]),quality_pass=bool(ok[k]),source_count_before=len(hh),last_stored_frame=last,required_spacing=spacing,expected_decision=reason,prior_write_count=len(b.writes)))
  st.step(fr['events'],d,v);before=len(banks['original'].writes);shadowbefore=len(shadow.writes)
  for b in banks.values():b.step(fr['events'],d,v,f);assert b.fps==fps
  shadow.step(fr['events'],d,v,f);assert shadow.stats==banks['original'].stats and shadow.good==banks['original'].good;assert shadow.writes[shadowbefore:]==banks['original'].writes[before:];read.step(fr['events'],d,f)
  for row in pending:
   b=banks[row['arm']];actual=any(x['frame']==f and x['track_id']==179 for x in b.writes[row['prior_write_count']:]);assert actual==(row['expected_decision']=='accepted');row.update(actual_write=actual,source_count_after=len(b.entries.get(179,[])));special.append(row)
 assert dict(banks['original'].stats)==priorper[seq]['banks']['relaxed']['stats'];per.append(dict(scene=seq,frames=spec['frames'],queries=n,banks={arm:dict(stats=dict(b.stats),final_slots=sum(len(hh) for hh in b.entries.values()),final_native_banks=len(b.entries)) for arm,b in banks.items()},default_spacing_copy_exact=True,real_fps=fps));print('V119 AUDIT',seq,n,'default spacing copy exact',flush=True)
assert len(cases)==35 and sum(x['old_ready'] for x in cases)==31;oldcov=json.loads((c.previous.OUT/'coverage_counts.json').read_text())
for kind in ['verified_positive','known_negative','unknown']:assert counts['old_ready_'+kind]==oldcov['new_ready_'+kind]
c.save(c.OUT/'positive_cases.json',cases);c.save(c.OUT/'coverage_counts.json',dict(counts));c.save(c.OUT/'source179_write_decisions.json',special);c.save(c.OUT/'audit_complete.json',dict(cases=35,old_positive_ready=sum(x['old_ready'] for x in cases),new_positive_ready=sum(x['new_ready'] for x in cases),queries=sum(x['queries'] for x in per),training_frames=sum(x['frames'] for x in per),per_scene=per,single_parameter_changed=True,GT_used_only_for_offline_labels=True,default_spacing_copy_exact_queries=golden_queries,default_spacing_copy_stats_writes_exact_all_frames=True,real_fps_preserved=True,minimum_two_distinct_frame_samples_unchanged=True));print(json.dumps(dict(counts),indent=2));c.verify()

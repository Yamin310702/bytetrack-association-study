"""Training-only causal readiness audit; no settings changed and no model scores used."""
from pathlib import Path
import sys,json,pickle,collections,numpy as np,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'trainable_diverse_memory_v115'));import common115 as c
from bank114 import Bank
from features96 import Stream
from runtime115 import enrich

def main():
 p=c.verify();assert not(OUT/'audit_complete.json').exists();rows=pickle.load((c.OUT/'natural.pkl').open('rb'));want={(r['scene'],r['frame'],r['new_ID']):r for r in rows if ((r['labels']==1)&r['allowed']).any()};plan=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Only10alreadydesignatedTRAINvideos; no0023/24/27or0016/0020input. Explain35verifiedpositivequeriesand13unready. FrozenV115memorywriter/featurebuilder; no score/model/configselection before audit.',parent_plan_sha256=c.sha(c.OUT/'plan.json'),natural_sha256=c.sha(c.OUT/'natural.pkl'),positives=len(want),code_sha256=c.sha(H/'audit116.py'));c.save(OUT/'audit_plan.json',plan);cases=[];history=[];checks=[]
 for inp in c.inputs():
  seq=inp['sequence'];fps=inp['info']['fps'];spec=next(x for x in p['inputs'] if x['scene']==seq)
  with np.load(spec['cache']) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  bank=Bank(fps,capacity=8,overlap_limit=.3);stream=Stream(fps);log=collections.defaultdict(list);target_history={};count=0
  def detail(d,k):
   ok,q,ov=bank.quality(d);wh=d[k,2:4]-d[k,:2];reasons=[]
   if d[k,4]<.6:reasons.append('score_below_0.6')
   if wh.min()<16:reasons.append('box_side_below_16')
   if ov[k]>.3:reasons.append('overlap_above_0.30')
   return dict(quality_pass=bool(ok[k]),score=float(d[k,4]),width=float(wh[0]),height=float(wh[1]),min_side=float(wh.min()),overlap_fraction=float(ov[k]),reasons=reasons)
  for fr,hi in c.frames(seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];qs=stream.queries(fr,hi,d,v);ctx=enrich(qs,stream,bank,d,v,f)
   for q,x in zip(qs,ctx):
    key=seq,f,q['new_ID']
    if key not in want:continue
    r=want[key];js=np.flatnonzero((r['labels']==1)&r['allowed']);assert len(js)==1;j=int(js[0]);old=r['candidate_IDs'][j];hh=bank.entries.get(old,[]);targets=[]
    for ff,k in q['new_refs']:
     z=detail(d,k) if ff==f else target_history[ff,k];targets.append(dict(frame=ff,det_index=k,**z))
    targetok=all(z['quality_pass'] for z in targets);ready=bool(x['mask'][j].any());assert ready==bool(r['memory'][j,0]>=0);assert ready==(targetok and len(hh)>=2);sourcebad=len(hh)<2;targetbad=not targetok;category='ready' if ready else 'target_only' if targetbad and not sourcebad else 'source_only' if sourcebad and not targetbad else 'target_and_source';reasons=sorted({y for z in targets for y in z['reasons']});hist=log[old];qualitypass=[z for z in hist if z['quality_pass'] and z['vector_nonzero']];case=dict(scene=seq,frame=f,new_ID=q['new_ID'],old_ID=old,target_GT=r['target_GT'],ready=ready,category=category,source_bank_count=len(hh),source_bank_refs=[(z['frame'],z['det_index']) for z in hh],target_quality_pass=targetok,target_reasons=reasons,targets=targets,source_high_write_opportunities=len(hist),source_quality_pass_opportunities=len(qualitypass),source_rejection_counts=dict(collections.Counter(z['write_decision'] for z in hist)),source_quality_failure_reasons=dict(collections.Counter(y for z in hist for y in z['reasons'])),source_history=hist.copy());cases.append(case);count+=1
   # Observe each write decision before original Bank.step. No rule is changed.
   ok,quality,ov=bank.quality(d)
   for ev in fr['events']:
    k=ev['det_index'];tid=ev['track_id'];z=detail(d,k);target_history[f,k]=z
    if ev['stage'] not in ['birth','high','confirmation']:continue
    hh=bank.entries.get(tid,[]);nonzero=bool(np.linalg.norm(v[k])>0);reason='accepted'
    if not ok[k] or not nonzero:reason='quality_or_vector_rejected'
    elif hh and f-max(a['frame'] for a in hh)<max(1,round(.1*fps)):reason='spacing_rejected'
    elif len(hh)>=2:
     cos=np.array([v[k]@a['vector'] for a in hh]);closest=int(cos.argmax())
     if cos[closest]>.95 and quality[k]<=hh[closest]['quality']:reason='duplicate_lower_quality_rejected'
     elif cos[closest]<=.95 and len(hh)>=8 and quality[k]<=min(a['quality'] for a in hh):reason='full_lower_quality_rejected'
    log[tid].append(dict(frame=f,det_index=k,stage=ev['stage'],vector_nonzero=nonzero,write_decision=reason,bank_count_before=len(hh),**z))
   before=len(bank.writes);bank.step(fr['events'],d,v,f);actual={(a['frame'],a['track_id'],a['det_index']) for a in bank.writes[before:]};predicted={(f,ev['track_id'],ev['det_index']) for ev in fr['events'] if ev['stage'] in ['birth','high','confirmation'] and log[ev['track_id']][-1]['frame']==f and log[ev['track_id']][-1]['write_decision']=='accepted'};assert actual==predicted,(seq,f,'observer write mismatch');stream.step(fr['events'],d,v);target_history={k:z for k,z in target_history.items() if k[0]>=f-1}
  checks.append(dict(scene=seq,positive_queries=count,all_readiness_and_write_observer_exact=True));print('AUDIT116',seq,count,flush=True)
 assert len(cases)==35 and sum(not r['ready'] for r in cases)==13
 bad=[r for r in cases if not r['ready']];summary=dict(positive_queries=35,ready=22,unready=13,exclusive_categories=dict(collections.Counter(r['category'] for r in bad)),target_failure_reasons=dict(collections.Counter(y for r in bad for y in r['target_reasons'])),source_bank_counts=dict(collections.Counter(r['source_bank_count'] for r in bad)),source_failure_query_count=sum(r['source_bank_count']<2 for r in bad),source_rejections_query_presence=dict(collections.Counter(y for r in bad if r['source_bank_count']<2 for y in r['source_rejection_counts'] if y!='accepted')),source_failure_quality_reasons=dict(collections.Counter(y for r in bad if r['source_bank_count']<2 for y in r['source_quality_failure_reasons'])))
 c.save(OUT/'positive_cases.json',cases);c.save(OUT/'unready13.json',bad);c.save(OUT/'audit_summary.json',summary);flat=[]
 for r in cases:flat.append({k:v for k,v in r.items() if k not in ['targets','source_history','source_bank_refs']})
 c.write(OUT/'positive_cases.csv',flat);c.save(OUT/'audit_complete.json',dict(plan_sha256=c.sha(OUT/'audit_plan.json'),cases_sha256=c.sha(OUT/'positive_cases.json'),checks=checks,training_only=True,no_model_or_setting_changed=True));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

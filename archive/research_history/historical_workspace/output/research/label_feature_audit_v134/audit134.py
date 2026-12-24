"""Independently reconstruct physical identity and continuity-policy label axes."""
import common134 as c
import numpy as np,json,pickle,csv,collections,bisect
def main():
 p=c.verify();assert not (c.OUT/'audit_started.json').exists();c.save(c.OUT/'audit_started.json',dict(original_labels_read_only=True));natural=pickle.load(open(c.data.OUT/'examples.pkl','rb'));lookup={(r['scene'],r['view'],r['frame'],r['new_ID']):r for r in natural};probes=pickle.load(open(c.parent.parent.OUT/'probe_examples.pkl','rb'));owner=c.data.parent.data.module('auditowner134',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 native=collections.defaultdict(list)
 for r in csv.DictReader(open(c.data.parent.OUT/'tracking/mining/CLEAR_matches.csv')):native[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in native.values():rr.sort()
 records=[];probe_records=[];checks=[];counts=[]
 for inp in p['inputs']:
  seq=inp['scene'];fps=inp['fps'];gtpath=next(r['path'] for r in p['GT'] if r['scene']==seq);gt=np.loadtxt(gtpath,delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  mismatch=0;checked=0
  def axes(q,j):
   cand=q['candidates'][j];new=[own(ref) for ref in q['new_refs']];target=new[0] if len(new)==2 and new[0] is not None and new[0]==new[1] else None;high=[own(ref) for ref in cand['high_refs']];anchor=high[0] if len(high)>=2 and high[0] is not None and high[0]==high[1] else None;recent=[own(ref) for ref in cand['recent_refs']];tail=[own(ref) for ref in q['source_refs'][j]];cf=anchor is not None and any(x is not None and x!=anchor for x in recent);tailcf=len({x for x in tail if x is not None})>=2;past=native.get((seq,target),[]);ii=bisect.bisect_left(past,(q['birth'],-1));prior=past[ii-1][1] if ii else None
   return target,anchor,cf,tailcf,prior,high,recent,tail
  for fr in c.data.records(seq):
   for view in ['stock','extended']:
    for q in fr[view]:
     row=lookup[seq,view,q['frame'],q['new_ID']]
     for j,cand in enumerate(q['candidates']):
      target,anchor,cf,tailcf,prior,high,recent,tail=axes(q,j);allowed=bool(cand['allowed']);same=target is not None and anchor is not None and target==anchor;different=target is not None and anchor is not None and target!=anchor
      if not allowed:y=0;reason='structural_unsafe';category='structural_ineligible'
      elif target is None or anchor is None:y=-1;reason='unknown_identity';category='identity_unknown'
      elif cf:y=0;reason='source_identity_conflict';category='source_conflict_same_anchor' if same else 'wrong_person_conflicted'
      elif different:y=0;reason='different_person';category='wrong_person_clean'
      elif prior is None:y=-1;reason='no_verified_prior';category='same_person_no_verified_prior'
      elif cand['old_ID']!=prior:y=0;reason='wrong_prior_ID';category='same_person_wrong_prior'
      else:y=1;reason='verified_prior_relink';category='strict_correct'
      assert prior==row['prior_ID'];assert target==row['target_GT'];mismatch+=int(y!=row['labels'][j] or reason!=row['reasons'][j]);checked+=1
      assert np.array_equal(q['context'][j,38:56],q['source'][j]);gap=int(row['gap_frames'][j]);records.append(dict(scene=seq,view=view,frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],case=row['case'],edge=f'{row["case"]}:{cand["old_ID"]}',allowed=allowed,label=int(row['labels'][j]),reason=row['reasons'][j],category=category,target_GT=target,source_anchor_GT=anchor,anchor_same_person=same,anchor_wrong_person=different,recent_source_conflict=cf,tail12_conflict=tailcf,tail_unknowns=sum(x is None for x in tail),prior_raw_ID=prior,prior_equals_source=prior==cand['old_ID'] if prior is not None else None,gap_frames=gap,long_gap=gap>int(fps),context=q['context'][j].copy(),source=q['source'][j].copy(),high_refs=cand['high_refs'],new_refs=q['new_refs']))
  assert mismatch==0
  for q in probes:
   if q['scene']!=seq:continue
   for j,cand in enumerate(q['candidates']):
    # Probe counterpart is a counterfactual source history, not an actual prior-ID action.
    target,anchor,cf,tailcf,prior,high,recent,tail=axes(q,j);same=target is not None and anchor is not None and target==anchor;different=target is not None and anchor is not None and target!=anchor;label=int(q['labels'][j]);allowed=bool(cand['allowed']);reason=q['reasons'][j]
    if label==1:assert same and not tailcf
    if label==0:assert different or tailcf
    probe_records.append(dict(scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],case=q['case'],edge=f'{q["case"]}:{cand["old_ID"]}',allowed=allowed,label=label,reason=reason,target_GT=target,source_anchor_GT=anchor,anchor_same_person=same,anchor_wrong_person=different,recent_source_conflict=cf,tail12_conflict=tailcf,long_gap=q['gap']>int(fps),gap_frames=q['gap'],context=q['context'][j].copy(),source=q['source'][j].copy(),high_refs=cand['high_refs'],new_refs=q['new_refs'],masked_known_by_selection=label<0 and reason!='unknown_anchor_identity'))
  ss=[r for r in records if r['scene']==seq and r['view']=='extended'];counter=collections.Counter(r['category'] for r in ss if r['allowed']);longcounter=collections.Counter(r['category'] for r in ss if r['allowed'] and r['long_gap']);checks.append(dict(scene=seq,labels_and_reasons_checked=checked,mismatches=mismatch,context_contains_source18_exact=True));counts.append(dict(scene=seq,unique_queries=len({r['case'] for r in ss}),eligible_edges=sum(r['allowed'] for r in ss),structural_edges=sum(not r['allowed'] for r in ss),counts=dict(counter),long_counts=dict(longcounter)));print('AUDIT',seq,'labels',checked,'mismatches',mismatch,'eligible',counter,'long',longcounter,flush=True)
 for name,value in [('natural_audit.pkl',records),('probe_audit.pkl',probe_records)]:
  with (c.OUT/name).open('wb') as h:pickle.dump(value,h,protocol=5)
 simple=[{k:v for k,v in r.items() if k not in ['context','source','high_refs','new_refs']} for r in records];c.write(c.OUT/'natural_labels.csv',simple);c.write(c.OUT/'probe_labels.csv',[{k:v for k,v in r.items() if k not in ['context','source','high_refs','new_refs']} for r in probe_records]);c.save(c.OUT/'label_audit.json',dict(checks=checks,per_scene=counts,original_labels_unchanged=True,files={x:c.sha(c.OUT/x) for x in ['natural_audit.pkl','probe_audit.pkl']}))
 teacher=[];temporal=[];idx={(r['scene'],r['frame'],r['new_ID'],r['old_ID']):r for r in records if r['view']=='extended'}
 for f in (c.parent.OUT/'teacher_targets').glob('*.json'):
  d=json.loads(f.read_text())
  for a in d['actions']:
   r=idx[a['scene'],a['frame'],a['new_ID'],a['old_ID']];teacher.append(dict(seed=d['seed'],held_scene=d['held_scene'],scene=a['scene'],frame=a['frame'],new_ID=a['new_ID'],old_ID=a['old_ID'],category=r['category'],label=a['label'],protected=a['protected'],long_gap=r['long_gap']))
 for t in pickle.load(open(c.data.OUT/'temporal_rivals.pkl','rb')):
  neg=natural[t['negative_row']];pos=natural[t['positive_row']];ni=t['negative_candidate'];pi=t['positive_candidate'];n=idx[neg['scene'],neg['frame'],neg['new_ID'],neg['candidate_IDs'][ni]];a=idx[pos['scene'],pos['frame'],pos['new_ID'],pos['candidate_IDs'][pi]];temporal.append(dict(scene=t['scene'],old_ID=t['old_ID'],earlier_frame=neg['frame'],later_frame=pos['frame'],earlier_category=n['category'],later_category=a['category'],earlier_target_GT=n['target_GT'],later_target_GT=a['target_GT']))
 c.write(c.OUT/'teacher_label_audit.csv',teacher);c.write(c.OUT/'temporal_label_audit.csv',temporal);c.save(c.OUT/'teacher_audit.json',dict(repeated_evaluations_by_category=dict(collections.Counter(r['category'] for r in teacher)),unique_action_keys_by_category={cat:len({(r['scene'],r['frame'],r['new_ID'],r['old_ID']) for r in teacher if r['category']==cat}) for cat in sorted({r['category'] for r in teacher})},temporal_earlier_categories=dict(collections.Counter(r['earlier_category'] for r in temporal))))
if __name__=='__main__':main()

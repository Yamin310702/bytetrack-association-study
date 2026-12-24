"""Offline-only GT ownership of accepted recovery events; ambiguous labels are unknown."""
import common as c
import json,csv,gzip,statistics
import numpy as np

def main():
 plan=c.verify();rows=[];summaries=[]
 for inp in plan['inputs']:
  seq=inp['sequence'];assert c.sha(inp['GT'])==inp['GT_sha256'];g=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);boxes=g[:,2:6].copy();boxes[:,2:]+=boxes[:,:2];valid=(g[:,6]!=0)&(g[:,7]==1);owner_cache={}
  def owner(f,box):
   key=(f,*box)
   if key in owner_cache:return owner_cache[key]
   ix=np.flatnonzero(g[:,0]==f)
   if not len(ix):owner_cache[key]=None;return None
   b=boxes[ix];a=np.asarray(box,float);wh=np.maximum(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]),0);inter=wh.prod(1);aa=np.maximum(a[2:]-a[:2],0).prod();bb=np.maximum(b[:,2:]-b[:,:2],0).prod(1);ov=np.divide(inter,aa+bb-inter,out=np.zeros_like(inter),where=aa+bb-inter>0);hits=ix[ov>=.5];good=[k for k in hits if valid[k]];ignored=[k for k in hits if not valid[k]];value=int(g[good[0],1]) if len(good)==1 and not ignored else None;owner_cache[key]=value;return value
  for gap in plan['gaps']:
   for e in c.entries(gap,plan):
    with gzip.open(c.OUT/'recovery_events'/e['variant']/f'{seq}.json.gz','rt') as h:events=json.load(h)
    for r in events:
     assert all(v['frame']<r['frame'] for v in r['past']);past=[owner(int(h['frame']),h['box']) for h in r['past']];src=past[0] if len(past)==2 and past[0] is not None and past[0]==past[1] else None;dst=owner(int(r['frame']),r['box']);label='unknown' if src is None or dst is None else ('same_GT' if src==dst else 'different_GT');missing=r['elapsed']-1;assert 1<=missing<=gap;rows.append(dict(sequence=seq,variant=e['variant'],gap=gap,arm='V31' if e['arm']=='Learned' else e['arm'],seed=e['seed'],frame=r['frame'],track_id=r['track_id'],missing_frames=missing,new_long_gap=missing>=2,source_GT='' if src is None else src,current_detection_GT='' if dst is None else dst,label=label,score=r['score']))
 for e in [e for gap in plan['gaps'] for e in c.entries(gap,plan)]:
  for subset in ['all_recovery','new_long_gap_only']:
   rr=[r for r in rows if r['variant']==e['variant'] and (subset=='all_recovery' or r['new_long_gap'])];good=sum(r['label']=='same_GT' for r in rr);bad=sum(r['label']=='different_GT' for r in rr);unknown=sum(r['label']=='unknown' for r in rr);summaries.append(dict(variant=e['variant'],gap=e['gap'],arm='V31' if e['arm']=='Learned' else e['arm'],seed=e['seed'],subset=subset,accepted_events=len(rr),verified_same_GT=good,verified_different_GT=bad,unknown=unknown,precision_on_verifiable_pct=100*good/(good+bad) if good+bad else '',verifiable_fraction_pct=100*(good+bad)/len(rr) if rr else ''))
 means=[]
 for gap in plan['gaps']:
  for arm in ['IoU','Appearance','V31']:
   for subset in ['all_recovery','new_long_gap_only']:
    rr=[r for r in summaries if r['gap']==gap and r['arm']==arm and r['subset']==subset];q=dict(gap=gap,arm=arm,subset=subset,seeds=len(rr))
    for k in ['accepted_events','verified_same_GT','verified_different_GT','unknown']:q[k]=statistics.mean(r[k] for r in rr)
    denom=q['verified_same_GT']+q['verified_different_GT'];q['precision_on_verifiable_pct']=100*q['verified_same_GT']/denom if denom else '';q['verifiable_fraction_pct']=100*denom/q['accepted_events'] if q['accepted_events'] else '';means.append(q)
 for name,rr in [('recovery_labels',rows),('recovery_summary',summaries),('recovery_means',means)]:
  if rr:
   with (c.OUT/f'{name}.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 c.save(c.OUT/'recovery_audit_checks.json',dict(GT_only_offline=True,strict_two_past_owners=True,ignored_or_ambiguous_or_unowned_unknown=True,ownership_IoU=.5,matched_recovery_events=len(rows),gap_scope_all_valid=True,precision_is_conditional_not_full_ID_accuracy=True));print('RECOVERY LABELS COMPLETE',len(rows))
if __name__=='__main__':main()

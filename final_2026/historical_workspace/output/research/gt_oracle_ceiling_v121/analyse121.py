"""Apply predeclared stopping rule; expose unmatched and displaced switches."""
import common121 as c
import csv,json,collections

def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def key(r):return r['sequence'],int(r['frame']),int(r.get('gt_id',r.get('GT')))
def main():
 p=c.verify();assert (c.OUT/'evaluation_complete.json').exists()
 metrics=read(c.OUT/'tracking/oracle/metrics.csv');native=read(c.OUT/'tracking/oracle/CLEAR_matches.csv');events=read(c.OUT/'target_events.csv');actions=read(c.OUT/'oracle_actions.csv')
 original=read(c.previous.parent.OUT/'tracking/external/metrics.csv')
 for r in metrics:
  if r['variant']!='V95_control':continue
  old=next(q for q in original if q['variant']=='V95_s20261203' and q['sequence']==r['sequence'])
  for k in r:
   if k not in ['variant','sequence']:assert float(r[k])==float(old[k]),(r['sequence'],k,r[k],old[k])
 checks=[]
 for m in p['methods']:
  nn=[r for r in native if r['variant']==m]
  for seq in p['selected']:
   inc=read(c.OUT/'incremental_matches'/m/f'{seq}.csv');expected=[r for r in nn if r['sequence']==seq]
   assert len(inc)==len(expected)
   for a,b in zip(inc,expected):
    for k in ['sequence','variant','frame','track_id','gt_id','IDSW']:assert a[k]==b[k],(m,seq,k,a,b)
    assert abs(float(a['IoU'])-float(b['IoU']))<1e-12
   checks.append(dict(variant=m,sequence=seq,incremental_matches_native_exact=True))
 target={key(r) for r in p['cases']};baseline=[r for r in native if r['variant']=='V95_control'];base_sw={key(r) for r in baseline if r['IDSW']=='True'}
 assert len(target)==136 and target<=base_sw
 summary=[];case_rows=[];combined={r['variant']:r for r in metrics if r['sequence']=='COMBINED_SEQ'};b=combined['V95_control']
 for m in p['methods']:
  cur={key(r):r for r in native if r['variant']==m};sw={k for k,r in cur.items() if r['IDSW']=='True'}
  gone_matched=sum(k in cur and k not in sw for k in target);unmatched=sum(k not in cur for k in target);persistent=sum(k in sw for k in target)
  assert gone_matched+unmatched+persistent==136
  cc=combined[m];delta={k:float(cc[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']}
  row=dict(variant=m,target_switches=136,target_now_matched_without_switch=gone_matched,target_still_switch=persistent,target_now_unmatched=unmatched,
    all_baseline_switch_keys_removed=len(base_sw-sw),new_switch_keys=len(sw-base_sw),net_IDSW_reduction=int(float(b['IDSW'])-float(cc['IDSW'])),
    source_status=dict(collections.Counter(r['status'] for r in events if r['variant']==m)),oracle_actions=dict(collections.Counter(r['action'] for r in actions if r['variant']==m)),
    metrics=cc,delta_vs_V95=delta,
    exceeds_predeclared_headroom_cutoff=gone_matched>13 and float(b['IDSW'])-float(cc['IDSW'])>13,
    no_higher_FN_no_lower_IDF1=delta['FN']<=0 and delta['IDF1']>=0)
  summary.append(row)
  for k in sorted(target):
   r=cur.get(k);ev=next(q for q in events if q['variant']==m and key(q)==k)
   case_rows.append(dict(sequence=k[0],frame=k[1],GT=k[2],variant=m,outcome='unmatched' if r is None else ('still_switch' if k in sw else 'matched_no_switch'),**{q:ev[q] for q in ['source_raw','source_public','det','live_source','status']}))
 any_headroom=any(r['exceeds_predeclared_headroom_cutoff'] for r in summary if r['variant']!='V95_control')
 result=dict(summary=summary,checks=checks,baseline_metrics_exact=True,independent_IDTP_checks=9,target_definition='136 primary-seed V95-only-vs-official baseline switch keys, not136 net switches. All170 baseline switch keys and any new keys are also measured.',
   decision='Headroom passes the predeclared cutoff. A training-free GT-free design may be tested on TRAINING scenes, with settings chosen there only; no deployable improvement proved.' if any_headroom else 'STOP steps2-6 for now under the predeclared rule. These event-triggered live-source interventions do not provide clear net switch headroom. This does not prove all candidate rescue, longer retention or globally optimized association cannot help.',
   limitations=['GT-derived event triggers and current GT associations are offline assistance, not deployable information.','Limited single primary seed and three already reused scenes; no independent generalization claim.','GT_gate_only is pool-preserving edge expansion; GT_forced_live also overrides eligibility and assignment but not source expiry.','The constrained forced-live run is an empirical intervention, not an optimal/global mathematical ceiling.','A switch missing at the original event may have moved elsewhere; whole-sequence new switches and unmatched events are reported.','Each arm uses its own last matched source, so divergence changes the source and later candidate availability.'])
 c.write(c.OUT/'target_case_outcomes.csv',case_rows);c.write(c.OUT/'summary.csv',[dict(variant=r['variant'],target_fixed_matched=r['target_now_matched_without_switch'],target_still_switch=r['target_still_switch'],target_unmatched=r['target_now_unmatched'],new_switch_keys=r['new_switch_keys'],net_IDSW_reduction=r['net_IDSW_reduction'],**{k:r['metrics'][k] for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']}) for r in summary]);c.save(c.OUT/'analysis.json',result)
 print(json.dumps(result,indent=2));return result
if __name__=='__main__':main()

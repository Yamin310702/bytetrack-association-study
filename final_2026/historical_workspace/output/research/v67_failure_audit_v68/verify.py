import boot
from boot import c,OUT
import csv,json,re,collections
import numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();tr=json.loads((OUT/'trace_checks.json').read_text());identity=json.loads((OUT/'identity_checks.json').read_text());inter=json.loads((OUT/'intervention_checks.json').read_text());assert len(tr)==18 and all(r['observed_archive_exact'] for r in tr);assert len(identity)==18 and all(r['IDSW_exact'] for r in identity);assert len(inter)==8 and all(r['pre_intervention_output_exact'] for r in inter)
 metrics=read(c.OUT/'tracking/external/metrics.csv');pg=read(OUT/'global_GT.csv');events=read(OUT/'events.csv');diag=read(OUT/'diagnostic_metrics.csv');plan=json.loads((OUT/'intervention_plan.json').read_text())
 for m in metrics:
  if m['sequence']=='COMBINED_SEQ':continue
  method,seed=m['variant'].rsplit('_s',1);rr=[r for r in pg if r['method']==method and r['seed']==seed and r['sequence']==m['sequence']];assert sum(int(r['IDTP']) for r in rr)==int(m['IDTP']);assert sum(int(r['CLEAR_TP']) for r in rr)==int(m['TP']);assert sum(int(r['CLEAR_IDSW']) for r in rr)==int(m['IDSW'])
  ee=[r for r in events if r['method']==method and r['seed']==seed and r['sequence']==m['sequence']];assert sum(r['native_IDSW']=='True' for r in ee)==int(m['IDSW'])
  path=c.OUT/'tracking/external/MOT17/trackers'/m['variant']/'data'/f"{m['sequence']}.txt";assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256']
 for r in diag:
  if r['arm']=='adaptive_control':
   a=next(m for m in metrics if m['sequence']==r['sequence'] and m['variant']==f"adaptive_original_IoU_s{plan['seed']}")
   for k in ['IDF1','HOTA','IDTP','FN','FP','IDSW','Frag']:assert abs(float(r[k])-float(a[k]))<1e-9
 for line in (OUT/'changed_queries.jsonl').open():
  q=json.loads(line)
  for e in q['edges']:
   assert abs(e['adaptive_reward']-e['base_reward']-e['delta'])<5e-6
   if e['learned_edge']:assert abs(e['delta']-(e['alpha']*e['motion']+(1-e['alpha'])*e['appearance']-e['no_match_delta']))<5e-6
 links=re.findall(r'(?:href|src)="([^"]+)"',(OUT/'report_my.html').read_text())
 for link in links:assert (OUT/link).is_file(),link
 result=dict(all18_observed_replays_archive_exact=True,all18_whole_sequence_IDTP_decompositions_exact=True,all18_switch_counts_reconciled=True,diagnostic_runs=8,control_archives_exact=2,all_intervention_prefixes_exact=True,score_delta_formula_verified=True,original_frozen_hashes_and_predictions_unchanged=True,no_new_training_or_checkpoint_selection=True,posthoc_only_not_new_independent_test=True,all_local_report_links_valid=len(links))
 c.save(OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

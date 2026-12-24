import common113 as c
import json,csv,datetime
p=c.verify();done=json.loads((c.OUT/'forward_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);old=json.loads((c.ROOT/'frozen_validation_v96/results/extraction_complete.json').read_text());locked={r['path']:r['sha256'] for r in old['files']};checks=[]
for s in p['scenes']:
 for part in ['gt/gt.txt','seqinfo.ini']:
  path=c.Path(p['data_root'])/'train'/s/part;assert str(path) in locked and c.sha(path)==locked[str(path)];checks.append(dict(path=str(path),archive_sha256_exact=True))
for name in ['metrics.csv','combined_metrics.csv']:
 assert c.sha(c.OUT/name)==c.sha(c.parent.OUT/'tracking/external'/name)
rows=list(csv.DictReader((c.OUT/'combined_metrics.csv').open()));lookup={r['variant']:r for r in rows}
for s in c.SEEDS:
 for k in ['FN','FP','Frag','TP']:assert lookup[f'V95_s{s}'][k]==lookup['V82'][k]
cohort=json.loads((c.OUT/'position_cohorts.json').read_text());assert cohort['shared_GT_frame_gap_keys']>0
r=json.loads((c.OUT/'completion_checks.json').read_text());r.update(archived_GT_and_seqinfo_exact_checks=6,accuracy_metric_files_archive_byte_exact=True,all3_V95_FN_FP_Frag_TP_equal_V82=True,shared_position_count=cohort['shared_GT_frame_gap_keys'],completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat());c.save(c.OUT/'completion_checks.json',r);c.save(c.OUT/'GT_archive_checks.json',checks);print('V113 final checks passed, six GT/seqinfo archive hashes exact.')

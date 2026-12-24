from boot import c,OUT,METHOD
import json,csv,re,collections,numpy as np
from scipy.optimize import linear_sum_assignment
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();native=json.loads((OUT/'native_checks.json').read_text());audit=json.loads((OUT/'audit_checks.json').read_text());assert len(native)==len(audit)==6 and sum(r['FN'] for r in native)==sum(r['FN'] for r in audit)==8190;assert all(r['trace_plain_archive_exact'] for r in audit);assert sum(r['frames'] for r in audit)==1908
 for e in p['inputs']:assert c.sha(e['cache'])==e['cache_sha256'] and c.sha(e['GT'])==e['GT_sha256'];assert e['sequence'] in p['comparison_scenes']
 for seed in p['seeds']:
  path=c.OUT/'models'/METHOD/f's{seed}'/'best.pt';assert c.sha(path)==json.loads(path.with_name('summary.json').read_text())['sha256']
 cases=json.loads((OUT/'candidate_plan.json').read_text())['cases'];assert len(cases)==222;assert all(r['source_owner']==r['target_owner']==r['GT'] for r in cases)
 checks=[]
 for seed in p['seeds']:checks.extend(json.loads((OUT/f'diagnostic_checks_s{seed}.json').read_text()))
 assert len(checks)==228 and all(r['prefix_archive_exact'] for r in checks);assert sum(r['control_archive_exact'] for r in checks)==6 and sum(r['applied'] for r in checks)==222
 metrics=read(OUT/'diagnostic_metrics.csv');assert len(metrics)==228
 for r in metrics:
  path=OUT/'diagnostic_tracking'/r['case']/'data'/f"{r['sequence']}.txt";receipt=json.loads(path.with_suffix('.json').read_text());assert c.sha(path)==receipt['prediction_sha256'] and not receipt['GT_runtime'];data=np.loadtxt(path,delimiter=',',ndmin=2);assert len({(int(v[0]),int(v[1])) for v in data})==len(data)
  if not r['frame']:
   for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(r[k+'_delta']))<1e-9
  else:
   assert r['target_recovered_with_requested_ID']=='True'
   requested=float(r['FN_delta'])<0 and float(r['IDSW_delta'])<=0
   strict=requested and not json.loads(r['GTs_with_more_IDSW']) and float(r['IDF1_delta'])>=-1e-9 and float(r['HOTA_delta'])>=-1e-9
   full=strict and float(r['FP_delta'])<=0 and float(r['Frag_delta'])<=0
   assert (r['requested_goal']=='True')==requested and (r['strict_identity_goal']=='True')==strict and (r['full_quality_goal']=='True')==full
 assert len(read(OUT/'recoverable_requested_goal.csv'))==105 and len(read(OUT/'recoverable_full_quality.csv'))==50
 assert len(read(OUT/'past_current_features_and_outcomes.csv'))==222 and len(read(OUT/'identity_handoff_audit.csv'))==222
 # Independent global-IDTP oracle for EVERY strict full-quality branch, controls, and the score-rejection case.
 n=c.module('v72_independent_IDTP',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=n.modules();identity=[]
 for r in metrics:
  if r['frame'] and r['full_quality_goal']!='True' and r.get('rejection')!='learned_nonpositive_reward':continue
  e=next(e for e in p['inputs'] if str(e['seed'])==r['seed'] and e['sequence']==r['sequence']);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(OUT/'diagnostic_tracking'),TRACKERS_TO_EVAL=[r['case']],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={r['sequence']:e['info']['validation_frames']});ds=cls(cfg);d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(r['case'],r['sequence']),'pedestrian');counts=np.zeros((d['num_gt_ids'],d['num_tracker_ids']),np.int64)
  for gt,tr,sim in zip(d['gt_ids'],d['tracker_ids'],d['similarity_scores']):a,b=np.nonzero(sim>=.5);np.add.at(counts,(gt[a],tr[b]),1)
  a,b=linear_sum_assignment(-counts);tp=int(counts[a,b].sum());idf1=200*tp/(d['num_gt_dets']+d['num_tracker_dets']);assert abs(idf1-float(r['IDF1']))<1e-9;identity.append(dict(case=r['case'],IDTP=tp,IDF1_exact=True))
 assert len(identity)==57;c.write(OUT/'independent_identity_checks.csv',identity)
 links=re.findall(r'(?:href|src)="([^"]+)"',(OUT/'report_my.html').read_text())
 for link in links:assert (OUT/link).is_file(),link
 result=dict(all8190_native_FN_cases_audited=True,six_trace_plain_archives_exact=True,diagnostic_candidate_pairs=222,all222_targets_recovered=True,all228_prefixes_exact=True,six_late_tracker_controls_archive_exact=True,no_duplicate_frame_track_outputs=True,requested_goal_pairs=105,full_quality_pairs=50,independent_whole_sequence_IDTP_checks=57,all_models_caches_GT_and_source_hashes_unchanged=True,no_training_or_V67_data=True,GT_selected_diagnostics_not_GT_free_policy=True,not_jointly_deployed_or_independent_test=True,report_local_links_valid=len(links))
 c.save(OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

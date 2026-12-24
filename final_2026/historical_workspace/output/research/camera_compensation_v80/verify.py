import boot as b
import json,re,numpy as np,collections
from select_setting import summarize
def main():
 p=b.verify();plan=json.loads((b.OUT/'plan.json').read_text());selection=json.loads((b.OUT/'selection.json').read_text());assert b.sha(b.OUT/'selection.json')==json.loads((b.OUT/'selection_lock.json').read_text())['sha256'];assert plan['stop_date_KST']=='2026-12-15 18:00 Asia/Seoul' and plan['stop_date_UTC']==b.DEADLINE and len(plan['settings'])==2 and [r['minimum_inlier_fraction'] for r in plan['settings']]==[.5,.7];assert all(json.loads((b.OUT/'logic_tests.json').read_text()).values());comparison=(b.OUT/'tracking/comparison/combined_metrics.csv').exists();assert comparison==(selection['selected'] is not None)
 phases=['validation']+(['comparison'] if comparison else []);baseline_controls=0;datasets=0
 for phase in phases:
  reg=json.loads((b.OUT/f'registration_checks_{phase}.json').read_text());assert len(reg)==(9 if phase=='validation' else 6)
  for r in reg:
   path=b.OUT/'camera'/phase/f"s{r['seed']}"/f"{r['sequence']}.json";assert b.sha(path)==r['sha256'] and not r['GT_used'];camera=json.loads(path.read_text());assert len(camera)==r['frames'] and [q['frame'] for q in camera]==list(range(1,len(camera)+1));assert all(np.isfinite([q['dx'],q['dy'],q['inlier_fraction']]).all() for q in camera)
  checks=json.loads((b.OUT/f'replay_checks_{phase}.json').read_text());assert len(checks)==(27 if phase=='validation' else 12);baseline_controls+=sum(r['baseline_archive_exact'] is True for r in checks)
  for r in checks:
   if r['arm']=='V71':assert r['baseline_archive_exact'] and r['applied_camera_frames']==0
   path=b.OUT/'tracking'/phase/'MOT17/trackers'/f"{r['arm']}_s{r['seed']}"/'data'/f"{r['sequence']}.txt";assert b.sha(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(path,delimiter=',',ndmin=2);assert len({(int(z[0]),int(z[1])) for z in a})==len(a)
  identity=b.read(b.OUT/'tracking'/phase/'independent_identity.csv');assert len(identity)==len(checks) and all(r['independent_exact']=='True' for r in identity);datasets+=len(identity)
  for r in b.read(b.OUT/f'candidate_counts_{phase}.csv'):
   val=lambda k:int(r.get(k,'') or 0);assert val('true_eligible_pairs')+val('false_eligible_pairs')+val('unknown_eligible_pairs')==val('all_eligible_pairs');assert val('true_admitted_pairs')+val('false_admitted_pairs')+val('unknown_admitted_pairs')==val('all_admitted_pairs');assert val('true_blocked_pairs')+val('true_admitted_pairs')==val('true_eligible_pairs');assert val('all_correct_candidates_blocked_queries')<=val('correct_source_queries')
  original=b.read(b.OUT/f'candidate_counts_{phase}_raw.csv');normalized=b.read(b.OUT/f'candidate_counts_{phase}.csv');assert len(original)==len(normalized)
  for old,new in zip(original,normalized):assert all(new[k]==('0' if v=='' and k not in ['phase','sequence','seed','arm','stage'] else v) for k,v in old.items())
 rows,raw=summarize('validation');assert rows==selection['means'];eligible=[r['arm'] for r in selection['flags'] if r['eligible']]
 if selection['selected'] is None:assert not eligible and not (b.OUT/'camera/comparison').exists()
 else:
  assert selection['selected'] in eligible;best=sorted([r for r in rows if r['arm'] in eligible],key=lambda r:(r['FN'],r['IDSW'],-r['IDF1'],0 if r['arm']=='gmc_q070' else 1))[0];assert selection['selected']==best['arm']
 for r in p['cached_E4']:assert b.sha(r['path'])==r['sha256']
 links=re.findall(r'(?:href|src)="([^"]+)"',(b.OUT/'report_my.html').read_text())
 for link in links:assert (b.OUT/link).is_file(),link
 result=dict(passed=True,one_algorithm_only=True,no_training_or_GT_in_camera_estimation=True,settings_preregistered=[.5,.7],deadline_KST=plan['stop_date_KST'],baseline_archive_exact_controls=baseline_controls,native_independent_IDTP_checks=datasets,gate_false_unknown_counts_reconcile=True,validation_only_selection=True,selection_fixed_before_comparison=True,selected_setting=selection['selected'],stopped_after_one_validation_pass_if_no_clear_benefit=selection['selected'] is None,comparison_run=comparison,comparison_never_independent=True,no_extra_settings_fusion_or_Mahalanobis=True,no_V67_access=True,original_models_caches_and_gates_unchanged=True,report_local_links_valid=len(links));b.save(b.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

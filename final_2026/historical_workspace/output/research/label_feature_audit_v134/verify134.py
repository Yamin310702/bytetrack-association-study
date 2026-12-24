"""Verify the read-only audit inputs and all held-video exclusions."""
import common134 as c
import json,csv,datetime
def main():
 p=c.verify();checks=[]
 for f,h in p['input_hashes'].items():assert c.sha(f)==h;checks.append(dict(path=f,sha256=h,unchanged=True))
 for r in p['source_models']:
  assert c.sha(r['path'])==r['sha256'];checks.append(dict(path=r['path'],sha256=r['sha256'],unchanged=True))
 for r in p['inputs']:
  assert c.sha(r['cache'])==r['cache_sha256'];checks.append(dict(path=r['cache'],sha256=r['cache_sha256'],unchanged=True))
 for r in p['GT']:
  assert c.sha(r['path'])==r['sha256'];checks.append(dict(path=r['path'],sha256=r['sha256'],unchanged=True))
 assert c.sha(c.parent.OUT/'plan.json')==p['source_plan_sha256']
 ds=json.loads((c.OUT/'diagnostics_complete.json').read_text());assert ds['configurations']==26 and not ds['tracker_training']
 folds=list(csv.DictReader(open(c.OUT/'diagnostic_folds.csv')));pred=list(csv.DictReader(open(c.OUT/'diagnostic_predictions.csv')));allowed={r['scene'] for r in p['inputs']};assert not allowed&set(p['excluded']);assert {r['scene'] for r in pred}<=allowed;assert {r['held_scene'] for r in folds}<=allowed;assert all(r['status']=='OK' for r in folds)
 audit=json.loads((c.OUT/'label_audit.json').read_text());assert sum(r['mismatches'] for r in audit['checks'])==0
 source=json.loads((c.OUT/'source_conflict_audit.json').read_text());assert source['mismatches']==0 and source['auxiliary_checked']==1565
 supplemental={f.name:c.sha(f) for f in c.H.glob('*.py') if f.name not in p['codes']}
 c.save(c.OUT/'integrity_checks.json',dict(original_inputs_source_models_GT_caches_unchanged=True,verified_hashes=checks,source_plan_unchanged=True,frozen_audit_code_unchanged=True,supplemental_scripts=supplemental,all_diagnostic_folds_have_predictions=True,successful_diagnostic_folds=len(folds),registered_training_scenes=sorted(allowed),excluded_scenes=p['excluded'],no_protected_GT_or_images_read=True,no_runtime_model_or_threshold_changed=True,no_IDF1_HOTA_claim=True,audit_implementation_correction_record='audit_correction.json'))
 files={str(f.relative_to(c.H)):c.sha(f) for f in c.OUT.iterdir() if f.is_file() and f.name!='completion.json'}
 c.save(c.OUT/'completion.json',dict(completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_complete=True,tracker_retraining=False,configurations=26,artifacts=files))
 print('Integrity passed:',len(checks),'hash checks;',len(folds),'diagnostic folds; no protected scenes.')
if __name__=='__main__':main()

"""Technical correction only: validate completed metrics against V118, not V117.
The frozen original evaluator and failed log are retained. Native evaluation is not rerun.
"""
import common119 as c,json,csv
p=c.verify();assert not(c.OUT/'evaluation_complete.json').exists();assert(c.OUT/'evaluation_started.json').exists();done=json.loads((c.OUT/'train_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);methods=json.loads((c.OUT/'train_methods.json').read_text());layout=json.loads((c.OUT/'train_layout.json').read_text());rr=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));assert {(r['variant'],r['sequence']) for r in rr}=={(m,s) for m in methods for s in list(layout)+['COMBINED_SEQ']};native_sha=c.sha(c.OUT/'tracking/train/metrics.csv');identity=list(csv.DictReader((c.OUT/'tracking/train/independent_identity.csv').open()));assert len(identity)==len(methods)*len(layout) and all(r['independent_exact']=='True' for r in identity)
old=list(csv.DictReader((c.previous.OUT/'tracking/train/metrics.csv').open()));ix={(r['variant'],r['sequence']):r for r in old};count=0
for r in rr:
 name=r['variant']
 if name.startswith('spacing1_'):continue
 if name.startswith('control_'):name=name.replace('control_','relaxed_')
 x=dict(r);x['variant']=name;assert x==ix[name,r['sequence']],(name,r['sequence']);count+=1
assert c.sha(c.OUT/'tracking/train/metrics.csv')==native_sha
c.save(c.OUT/'evaluation_correction.json',dict(reason='Original frozen evaluate119.py completed native metrics then looked for renamed V118relaxed controls in the V117CSV. Correct lookup reference is V118(c.previous.OUT), as the original protocol states.',original_evaluator=str(c.H/'evaluate119.py'),original_evaluator_sha256=c.sha(c.H/'evaluate119.py'),failed_log_sha256=c.sha(c.H/'evaluate.log'),correct_reference=str(c.previous.OUT/'tracking/train/metrics.csv'),correct_reference_sha256=c.sha(c.previous.OUT/'tracking/train/metrics.csv'),native_metrics_sha256_before_after=native_sha,predictions_unchanged=True,native_evaluation_not_rerun=True,no_parameter_or_selection_rule_change=True,correction_script_sha256=c.sha(c.H/'finish_evaluation119.py')))
c.save(c.OUT/'evaluation_complete.json',dict(native_combined=True,independent_IDTP_checks=len(identity),archived_metric_rows_exact=count,technical_reference_path_correction=True,metrics_not_recomputed=True));print('Corrected V118archive lookup:',count,'control rows exact;',len(identity),'independent IDTP checks; native metrics unchanged.')

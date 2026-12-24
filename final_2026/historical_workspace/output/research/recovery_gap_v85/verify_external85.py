import common85 as a
import json,csv,numpy as np
from transitions85 import measure
read=lambda f:list(csv.DictReader(f.open()))
p=a.verify();decision=a.OUT/'decision_lock.json';assert a.sha(decision)==json.loads((a.OUT/'decision_lock_hash.json').read_text())['sha256'];lock=json.loads(decision.read_text())
for name,h in lock['external_protocol_sha256'].items():assert a.sha(a.H/name)==h
assert a.sha(a.H/'inventory.json')==lock['unseen_inventory_sha256'];receipt=json.loads((a.OUT/'external_extraction.json').read_text());assert receipt['development_decision_sha256']==a.sha(decision)
for r in receipt['files']:assert a.sha(r['path'])==r['sha256']
meta=json.loads((a.OUT/'external_forward_lock.json').read_text());assert meta['selected_gap']==lock['selected_gap'];ids=read(a.OUT/'tracking/external/independent_identity.csv');assert len(ids)==2 and all(r['independent_exact']=='True' for r in ids)
gt=np.loadtxt(a.OUT/'external_GT'/meta['sequence']/'gt/gt.txt',delimiter=',',ndmin=2);assert np.array_equal(gt[:,6:9],np.ones_like(gt[:,6:9]));assert int(gt[:,0].min())>=1 and int(gt[:,0].max())<=meta['frames']
metrics=read(a.OUT/'tracking/external/combined_metrics.csv')
for r in metrics:assert int(r['TP'])+int(r['FN'])==len(gt)
t=measure(a.OUT/'tracking/external',{});a.write(a.OUT/'external_track_GT_transitions.csv',t);counts={m:sum(r['method']==m for r in t) for m in p['methods']}
a.save(a.OUT/'external_verification.json',dict(passed=True,selected_gap_locked_before_new_data=True,no_external_tuning=True,all_extracted_file_hashes_verified=len(receipt['files']),native_identity_audits=2,all_GT_rows_retained=True,GT_visibility_constant_one=True,no_true_visibility_occlusion_rate_claim=True,project_unseen_sequence=meta['sequence'],third_party_pretraining_overlap_not_excluded=True,whole_video_track_GT_transitions=counts));print((a.OUT/'external_verification.json').read_text())

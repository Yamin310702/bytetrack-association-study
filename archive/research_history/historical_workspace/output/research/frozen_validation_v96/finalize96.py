import common96 as c
from pathlib import Path
import json,csv
p=c.verify();P=c.OUT;receipt=json.loads((P/'extraction_complete.json').read_text());assert receipt['protocol_sha256']==c.sha(P/'plan.json.attempt1')
for r in receipt['files']:assert c.sha(r['path'])==r['sha256']
complete=json.loads((P/'forward_complete.json').read_text());assert complete['all_weights_and_buffers_unchanged'] and complete['GT_runtime'] is False
for row in complete['completed']:
 for f in row['files']:assert c.sha(f['path'])==f['sha256']
assert sum(r['frames'] for r in complete['completed'])==2649;identity=list(csv.DictReader((P/'tracking/external/independent_identity.csv').open()));assert len(identity)==12 and all(r['independent_exact']=='True' for r in identity)
assert json.loads((P/'empty_candidate_test.json').read_text())['passed'];assert json.loads((P/'preflight_compatibility.json').read_text())['all9_selected_outputs_byte_exact'];assert json.loads((P/'evaluation_complete.json').read_text())['predictions_locked_before_GT'];report=c.ROOT.parent/'pdf/V96_Independent_Validation_Korean_Burmese.pdf';assert report.exists();a=json.loads((P/'analysis.json').read_text())
c.save(P/'completion.json',dict(completed=True,frames=2649,selected=p['selected'],seeds=p['seeds'],biases=[r['bias'] for r in p['models']],all3_combined_pass=a['all3_seeds_pass_combined'],all_weights_source_protocol_and_prediction_hashes_verified=True,selected_files_rehashed=len(receipt['files']),independent_IDTP_checks=12,no_tuning_or_promotion=True,technical_retry_disclosed=True,compatibility_only_change='empty candidate mask dtype=bool',protected_sequences_not_accessed=p['excluded'],report=str(report),report_sha256=c.sha(report),analysis_sha256=c.sha(P/'analysis.json'),code_hashes={f.name:c.sha(f) for f in c.H.glob('*.py')}));print('V96 COMPLETE: hashes,12 IDTP checks,2649 frames,3seeds,PDF verified')

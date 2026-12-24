import common as c
import json,csv,hashlib,re
import numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();ready=json.loads((c.OUT/'readiness.json').read_text());extract=json.loads((c.OUT/'extraction.json').read_text());pre=json.loads((c.OUT/'preflight.json').read_text());checks=json.loads((c.OUT/'replay_checks.json').read_text());metrics=read(c.OUT/'tracking/external/metrics.csv');summary=json.loads((c.OUT/'summary.json').read_text());assert len(pre['checks'])==12 and all(r['archive_byte_exact'] for r in pre['checks']) and not pre['new_payload_read'];assert set(p['selected']).isdisjoint(p['used_sequences']) and len(p['used_sequences'])==28
 for e in p['usage_evidence']:assert c.sha(e['path'])==e['sha256']
 assert len({r['path'] for r in extract['files']})==len(extract['files']);assert extract['all_selected_files_CRC_verified']
 for entry in extract['files']:assert c.sha(c.DATA/entry['path'])==entry['sha256']
 assert len(ready['sequences'])==3 and ready['total_frames']==sum(r['frames'] for r in ready['sequences']) and ready['GT_rows']==sum(r['GT_rows'] for r in ready['sequences'])
 for s in ready['sequences']:
  root=c.DATA/'train'/s['sequence'];assert c.sha(root/'gt/gt.txt')==s['GT_sha256'] and c.sha(root/'seqinfo.ini')==s['seqinfo_sha256']
 for seed in p['seeds']:
  check=json.loads((c.OUT/'cache_checks'/f's{seed}.json').read_text());assert check['detector_unchanged'] and not check['GT_read'] and len(check['probes'])==2 and all(r['boxes_and_OSNet_exact'] for r in check['probes'])
  for s in ready['sequences']:
   seq=s['sequence'];cp=c.OUT/'cache'/f's{seed}'/f'{seq}.npz';meta=json.loads(cp.with_suffix('.json').read_text());assert c.sha(cp)==meta['sha256'] and meta['detector_sha256']==next(r['sha256'] for r in p['detectors'] if r['seed']==seed);chain=hashlib.sha256()
   for f in range(1,s['frames']+1):chain.update(bytes.fromhex(c.sha(c.DATA/'train'/seq/'img1'/f'{f:08d}.jpg')))
   assert chain.hexdigest()==meta['image_hash_chain'] and not meta['GT_read']
   with np.load(cp) as z:assert len(z['offsets'])==s['frames']+1 and z['reid'].shape==(len(z['boxes']),512) and np.isfinite(z['boxes']).all() and np.isfinite(z['reid']).all()
   paired=[]
   for method in p['methods']:
    pred=c.OUT/'tracking/external/MOT17/trackers'/f'{method}_s{seed}'/'data'/f'{seq}.txt';receipt=json.loads(pred.with_suffix('.json').read_text());assert c.sha(pred)==receipt['prediction_sha256'] and receipt['cache_sha256']==meta['sha256'];paired.append(receipt['cache_sha256'])
   assert len(set(paired))==1
 assert len(checks)==18 and all(r['weights_unchanged'] and not r['GT_runtime'] for r in checks)
 for r in metrics:
  n=ready['GT_rows'] if r['sequence']=='COMBINED_SEQ' else next(s['GT_rows'] for s in ready['sequences'] if s['sequence']==r['sequence']);assert int(r['TP'])+int(r['FN'])==n
 independent=read(c.OUT/'tracking/external/independent_identity.csv');assert len(independent)==18 and all(r['independent_exact']=='True' for r in independent)
 for r in independent:assert int(r['IDTP'])==int(next(m for m in metrics if m['sequence']==r['scene'] and m['variant']==r['method'])['IDTP'])
 ev=json.loads((c.OUT/'evaluation_checks.json').read_text());assert ev['all_GT_retained'] and not ev['training_on_new_sequences'] and not ev['checkpoint_or_threshold_selection_on_new_sequences']
 links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:
  if not link.startswith('https://'):assert (c.OUT/link).is_file(),link
 result=dict(new_sequences=p['selected'],frames_each_method=ready['total_frames'],GT_person_boxes=ready['GT_rows'],methods=2,seeds=3,tracking_runs=18,known_output_parity_checks=12,new_decoder_probe_checks=6,all_models_and_code_hashes_unchanged=True,pair_uses_identical_detections=True,all_frames_and_GT_retained=True,independent_global_IDTP_checks=18,core_goal=summary['core_FN_IDSW_goal'],full_quality_goal=summary['full_quality_goal'],no_new_sequence_training_or_tuning=True,project_unseen_sequences_in_known_domain=True,not_official_hidden_test=True,report_links=len(links))
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

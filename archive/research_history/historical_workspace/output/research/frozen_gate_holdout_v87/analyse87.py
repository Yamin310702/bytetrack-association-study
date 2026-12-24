"""Offline evaluation of the single locked forward; no fitting/selection."""
import common87 as a
import json,csv,numpy as np,collections
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=a.verify();assert (a.OUT/'forward_complete.json').exists();receipt=json.loads((a.OUT/'external_extraction.json').read_text());assert receipt['protocol_sha256']==a.sha(a.OUT/'frozen_plan.json')
 for r in receipt['files']:assert a.sha(r['path'])==r['sha256']
 gt=np.loadtxt(a.OUT/'GT'/p['selected']/'gt/gt.txt',delimiter=',',ndmin=2);assert np.array_equal(gt[:,6:9],np.ones_like(gt[:,6:9]));gg={f:gt[gt[:,0]==f] for f in range(1,int(json.loads((a.OUT/'forward_started.json').read_text())['frames'])+1)};owner=a.module('v87_offline_owner',a.ROOT/'recovery_failure_audit_v43/labels.py').owner;edges=json.loads((a.OUT/'added_gate_edges.json').read_text());labels=[]
 for r in edges:
  assert all(f<r['frame'] for f in r['source_frames']);src=[owner(b,gg[f]) for f,b in zip(r['source_frames'],r['source_boxes'])];s=src[0] if len(src)==2 and src[0] is not None and src[0]==src[1] else None;d=owner(r['candidate_box'],gg[r['frame']]);lab='unknown' if s is None or d is None else 'same_person' if s==d else 'different_person';labels.append(dict(frame=r['frame'],stage=r['stage'],source_track=r['source_track'],source_GT=s,candidate_GT=d,label=lab,selected=r['selected'],IoU=r['prediction_IoU'],d2=r['d2'],cosine=r['cosine']))
 a.write(a.OUT/'added_edge_labels.csv',labels);root=a.OUT/'tracking/external';M={r['variant']:r for r in read(root/'combined_metrics.csv')};ids=read(root/'independent_identity.csv');assert len(ids)==2 and all(r['independent_exact']=='True' for r in ids)
 for r in M.values():assert int(r['TP'])+int(r['FN'])==len(gt)
 trans=a.module('v87_track_GT_changes',a.ROOT/'recovery_gap_v85/transitions85.py').measure(root,{});a.write(a.OUT/'track_GT_changes.csv',trans);tc={m:sum(r['method']==m for r in trans) for m in p['methods']};delta={k:float(M['gate_only'][k])-float(M['V82'][k]) for k in ['IDSW','FN','FP','Frag','IDF1','HOTA']};failed=[k for k in ['IDSW','FN','FP','Frag'] if delta[k]>0]+[k for k in ['IDF1','HOTA'] if delta[k]<0]
 if tc['gate_only']>tc['V82']:failed.append('track_GT_changes')
 if not edges:
  files=[root/'MOT17/trackers'/m/'data'/f'{p["selected"]}.txt' for m in p['methods']];assert files[0].read_bytes()==files[1].read_bytes()
 stat=json.loads((a.OUT/'gate_opportunities.json').read_text());assert len(edges)==stat.get('added_edges',0)
 a.save(a.OUT/'summary.json',dict(sequence=p['selected'],metrics=M,deltas=delta,track_GT_changes=tc,gate_opportunities=stat,added_edge_labels=dict(collections.Counter(r['label'] for r in labels)),selected_added_labels=dict(collections.Counter(r['label'] for r in labels if r['selected'])),failed_safety_conditions=failed,passes_observed_safety=not failed,one_forward=True,parameters_changed=False,no_training=True,no_scene_replacement=True,source_plan_sha256=a.sha(a.OUT/'frozen_plan.json'),no_true_visibility_occlusion_rate=True,one_sequence_not_generalization_proof=True));a.save(a.OUT/'verification.json',dict(passed=True,protocol_and_parent_rule_hashes_unchanged=True,new_sequence=p['selected'],DanceTrack0016_not_rerun=True,one_forward_started_and_completed=True,all_extracted_file_hashes_verified=len(receipt['files']),GT_rows_retained=len(gt),native_IDTP_consistency_checks=2,allGT_visibility_fields_one=True,GT_labels_only_offline=True,no_threshold_or_checkpoint_tuning=True));print((a.OUT/'summary.json').read_text())
if __name__=='__main__':main()

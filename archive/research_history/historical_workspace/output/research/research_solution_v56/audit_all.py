"""Project-wide evidence inventory and protocol-separated research ledger."""
import common as c
import json,csv,numpy as np,collections

def stats(entries):
 q=pos=neg=mixed=unknown=0
 for e in entries:
  with np.load(e['path']) as zz:z={k:zz[k] for k in zz.files}
  for a,b in zip(z['offsets'][:-1],z['offsets'][1:]):
   y=z['labels'][a:b];q+=1;pos+=int((y==1).any());neg+=int(not (y==1).any());mixed+=int((y==1).any() and (y==0).any());unknown+=int((y<0).sum())
 return dict(queries=q,positive=pos,no_match=neg,mixed_person=mixed,unknown_candidate_labels=unknown)

def main():
 p=c.prepare();sources=[];roots=[r for r in c.ROOT.iterdir() if r.is_dir() and (r/'results').is_dir()]
 for parent in [c.ROOT/'shared_yolov8_motion',c.ROOT/'modular_bytetrack',c.ROOT/'modular_bytetrack/lost_size_study']:
  roots.extend(r for r in parent.iterdir() if r.is_dir() and (r/'results').is_dir())
 for root in sorted(set(roots)):
  d=root/'results';files=[]
  for name in ['plan.json','summary.json','verification.json','checks.json','combined_metrics.csv','means.csv','findings.json','evaluation_means.csv','validation_means.csv','selection.json']:
   f=d/name
   if not f.exists():continue
   row=dict(path=str(f),sha256=c.sha(f),bytes=f.stat().st_size)
   try:
    if f.suffix=='.json':r=json.loads(f.read_text());row['top_level_keys']=list(r)[:30] if isinstance(r,dict) else ['list',len(r)]
    else:
     with f.open() as h:rr=list(csv.DictReader(h));row['rows']=len(rr);row['columns']=list(rr[0]) if rr else []
   except Exception as e:row['read_error']=str(e)
   files.append(row)
  sources.append(dict(study=str(root.relative_to(c.ROOT)),result_files=files))
 c.save(c.OUT/'study_inventory.json',sources);c.write(c.OUT/'study_inventory.csv',[dict(study=s['study'],summary_files=len(s['result_files']),source_paths=' | '.join(f['path'] for f in s['result_files'])) for s in sources])
 comparison=[]
 for name,entries in [('V31_restored',p['restored_data']),('V49_thin',p['thin_data']),('later_selection',p['selection_data'])]:comparison.append(dict(dataset=name,**stats(entries)))
 c.write(c.OUT/'data_support_audit.csv',comparison)
 ledger=[
 ('Official ByteTrack reproduction','YOLOX, seven MOT17 half-validation sequences; separate protocol','Low-score second association reduced FN/IDSW, with FP trade-off. Not comparable directly to later YOLOv8 scores.','../../../results/comparison.csv'),
 ('Own KF/Hungarian/two-stage/lifecycle modules','Same cached YOLOX detections within modular ablation','Own implementations were numerically verified. Two-stage/lifecycle improved continuity, but individual metrics do not rise monotonically across all modules.','../modular_bytetrack/results/combined_metrics.csv'),
 ('Low threshold and adaptive floor','Previously inspected full MOT17/MOT20; early detector','Lower floor reduced FN but raised FP; adaptive rule did not consistently beat fixed rules. Threshold cannot create missing detections or identify a person.','../threshold_sweep/results/combined_metrics.csv'),
 ('Motion-distance gates and confidence-scaled R','Same old detector, seven full MOT17 scenes','Mahalanobis models uncertainty, not identity. Noise scaling gave small HOTA/IDF1 gain with fragmentation trade-off.','../custom_opencv_tracker/recovery_noise_study/combined_metrics.csv'),
 ('Gap recovery/birth/confirmation controls','Own tracker development sequences','More recovery increases available matches, but indiscriminate low-score births/recovery can create duplicates, wrong links, FP/Frag.','../custom_opencv_tracker/recovery_noise_study/combined_metrics.csv'),
 ('Appearance + EMA','Own YOLOv8 detector and fixed OSNet, earlier seven-window protocol','Appearance helped distinguish rivals; EMA is only reliable if gallery updates stay on the correct person. It cannot guarantee identity under uniform appearance/mixed crops.','../modular_bytetrack/lost_size_study/appearance_ranker/results/findings.json'),
 ('GRU/motion correction','Earlier own-model retrospective folds','Position correction alone yielded small/inconsistent identity gains; location proximity is not identity proof.','../modular_bytetrack/lost_size_study/residual_gru/results/combined_metrics.csv'),
 ('Shared YOLO/motion backpropagation','V15/V17 matched motion/detector training, first-half MOT','Backpropagation was implemented; changing detector training and inference motion changes different components. Detector checkpoint is now fixed across association comparisons.','../shared_yolov8_motion/alpha_training_v17/results/summary.json'),
 ('V29/V31 pair + no-match neural ranker','Original18424 then20192 training contexts; original scaler; all3seeds','Uniform-loss rollout-state expansion improved matched original model. V31 is already a trained own neural association model, not an untrained off-the-shelf tracker.','../shared_yolov8_motion/rollout_data_v31/results/summary.json'),
 ('Recovery-gap scope','Same V31 weights/caches on reused09/13 windows','Gap0,1,4,8 change FN/IDSW/Frag differently. There is no metric-independent universal best gap.','../gap_matching_ablation_v37/results/means.csv'),
 ('GT candidate-gate audit','Frozen V31/K4;04/05/11full and09/13windows','Gate excludes correct candidates in a small conditioned missing-gap subset. This does not establish a fraction of all FN that can be fixed.','../gt_gate_audit_v47/results/summary.json'),
 ('Gate expansion V48','Same frozen head/caches; original vs motion vs motion+appearance','Expanded V31 reduces dev IDSW but not all IDF1/HOTA. Frozen-scorer candidate-set shifts and added false edges matter.','../selective_gap_gate_v48/results/means.csv'),
 ('New two-head fusion V49','New596parameter architecture AND new thin15023-query data','Architecture, label policy, state coverage and training composition changed together. Failure cannot be attributed solely to architecture.','../adaptive_fusion_v49/results/means.csv'),
 ('Hard replay V50','124new contexts from weak fusion policies, same596parameters','Improved V49 but did not restore original759 no-match/396mixed-query data support, nor beat V31. Mining weak-policy failures is not the same as mining strong V31 failures.','../hard_fusion_v50/results/means.csv'),
 ('IDSW mechanism audit V51','849CLEAR events across repeated seeds; nonmutating replay','Most detailed causes remain unknown under strict ownership. In six clean cross events, motion/app magnitudes can disagree; six events are only three unique situations.','../identity_failure_audit_v51/results/summary.json'),
 ('Calibration V52','Frozen596heads; only2or3scalars trained','Lower IDSW/FP on dev but higher FN. Conditional static loss and a tiny eight-no-match selection subset are not whole-video identity objectives.','../calibrated_fusion_v52/results/means.csv'),
 ('Joint training V53','599trainable parameters versus3parameter control; identical batches','Actual gradient/weight updates confirmed; no overall tracking gain. More trainable parameters and more steps do not ensure generalization.','../joint_calibrated_fusion_v53/results/means.csv'),
 ('Retention selection V54','Later1394 reused MOTframes;12986queries,75no-match','Both constrained and unconstrained criteria selected already-trained V52 step0. Constraint itself did not yield a new improved checkpoint.','../retention_selection_v54/results/report_my.html'),
 ('Locked transfer V55','Three unused DanceTrack public-train sequences;3108frames','Preselected fusion/calibration failed to beat V31. Post-hoc V50 comparison reduced IDSW but lowered IDF1/HOTA. Already-observed data are now diagnostic, not future untouched confirmation.','../external_holdout_v55/results/report_my.html')]
 c.write(c.OUT/'research_ledger.csv',[dict(stage=a,protocol=b,finding=d,source=e) for a,b,d,e in ledger]);c.save(c.OUT/'all_work_audit_summary.json',dict(studies_inventoried=len(sources),summary_files_read=sum(len(s['result_files']) for s in sources),detailed_ledger_stages=len(ledger),scope='All available study-root summary/plan/combined-metric metadata inventoried; detailed synthesis of19research branches. Not a claim every raw video frame was manually reviewed.',data_support=comparison,root_cause_status='Directly observed protocol/data-support regression and score-scale failures; contribution of each cause to total error remains unproven until controlled ablation.'))
 print('ALL-WORK EVIDENCE INVENTORY COMPLETE',len(sources),sum(len(s['result_files']) for s in sources),comparison,flush=True)
if __name__=='__main__':main()

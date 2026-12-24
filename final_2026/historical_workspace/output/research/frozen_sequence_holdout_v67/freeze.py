"""Select by metadata/history only and lock all models BEFORE new images/GT are acquired."""
import common as c
import os,re,csv,json
def main():
 old=json.loads((c.ROOT/'external_holdout_v55/results/source_metadata.json').read_text());used=set();evidence=[]
 for root,dirs,files in os.walk(c.ROOT):
  dirs[:]=[d for d in dirs if d not in ['vendor','deps','__pycache__']]
  for file in files:
   if file not in ['metrics.csv','means.csv','combined_metrics.csv','posthoc_means.csv']:continue
   path=c.Path(root)/file
   with path.open() as h:
    rows=list(csv.DictReader(h))
   found={str(r.get('sequence',r.get('scene',''))) for r in rows};found={s for s in found if re.fullmatch(r'dancetrack\d{4}',s)}
   if found:used.update(found);evidence.append(dict(path=str(path),sha256=c.sha(path),sequences=sorted(found)))
 assert sorted(set(old['official_train_seqmap'])-used)[:3]==c.SELECTED
 assert all(not (p/s).exists() for p in (c.ROOT.parent.parent/'data/external').glob('*/train') for s in c.SELECTED)
 assert not c.DATA.exists(),'New dataset already exists: do not silently claim a fresh holdout'
 v66=json.loads((c.V66/'results/plan.json').read_text());models=[]
 for seed in v66['seeds']:
  base=next(r for r in v66['rank_models'] if r['seed']==seed);models.append(dict(method='E4_baseline',seed=seed,path=base['path'],sha256=c.sha(base['path'])))
  path=c.V66/'results/models/adaptive'/f's{seed}'/'best.pt';meta=json.loads(path.with_name('summary.json').read_text());assert c.sha(path)==meta['sha256'];models.append(dict(method='adaptive_original_IoU',seed=seed,path=str(path),sha256=meta['sha256'],selected_epoch=meta['best_epoch']))
 components=[dict(name='OSNet',path=str(c.ENCODER/'weights/osnet_x0_25_msmt17.pth'),sha256=c.sha(c.ENCODER/'weights/osnet_x0_25_msmt17.pth'))]
 plan=dict(date='2026-12-14',task='One-time frozen new-sequence transfer test: E4 baseline vs V66 adaptive-original-IoU',selected=c.SELECTED,selection_rule='First3sortedofficialpublictrainIDs not in actual project evaluation CSVs. Picked before new frame/GT/metric inspection; do not replace scenes based on outcome.',used_sequences=sorted(used),usage_evidence=evidence,
  metadata_only_reference_note='New IDs previously appeared only in V55 official whole-train seqmap metadata. Local frame/GT directories absent, no prior metric/output rows for selected IDs. Audit is project-scoped;notproofaboutallthirdpartypretraining.',
  dataset=dict(name='DanceTrack',official_split='public train',project_role='new-sequence frozen transfer holdout in a previously studied external domain;not official hidden test',data_root=str(c.DATA),revision=old['revision'],archives=old['archives'],sources=old['sources'],official_train_seqmap=old['official_train_seqmap']),
  methods=['E4_baseline','adaptive_original_IoU'],seeds=v66['seeds'],models=models,detectors=v66['detectors'],components=components,
  settings=dict(resolution=640,score_floor=.10,NMS_IoU=.70,max_detections=1000,high=.60,high_IoU=.30,low_IoU=.50,low_recovery_missing_gap=4,gate_mode='baseline',retention='int actual sequence fps',all_frames=True,gallery='original high-only EMA',same_detections_per_seed_pair=True),
  restrictions='No training,checkpointselection,threshold/seedtuning,scene replacement,ornewvariants on holdout. PrimarypreselectedcandidateV66adaptivewithoriginalIoUonly. All3seeds/all3sequencesreported,noseedwinner. Freezeandpreflightbeforedownload. DataGTonlyofflineevaluation.',
  sources={str(c.ROOT/f):c.sha(c.ROOT/f) for f in ['epoch4_adaptive_fusion_v66/fusion.py','selective_gap_gate_v48/tracker.py','shared_yolov8_motion/rollout_data_v31/network.py','shared_yolov8_motion/rollout_data_v31/features.py','modular_bytetrack/kalman.py','modular_bytetrack/assignment.py','moderate_hard_pilot_v46/native_metrics.py','external_holdout_v55/remote_zip.py','yolo_unfreeze_v58/infer.py','yolo_unfreeze_v58/net.py','shared_yolov8_motion/model.py','neural_recovery_reid/encoder.py','neural_recovery_reid/vendor/osnet.py']},
  code={file:c.sha(c.HERE/file) for file in ['common.py','freeze.py','download.py','ready.py','net.py','cache.py','preflight.py','replay.py','evaluate.py']})
 target=c.OUT/'frozen_plan.json';assert not target.exists(),'Frozen plan already exists';c.save(target,plan);c.save(c.OUT/'freeze_lock.json',dict(sha256=c.sha(target),frozen_before_new_payload=True));print('FROZEN',c.SELECTED,'used',len(used),'models',len(models),flush=True)
if __name__=='__main__':main()

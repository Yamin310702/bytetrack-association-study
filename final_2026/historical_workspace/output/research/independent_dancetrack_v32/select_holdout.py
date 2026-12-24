"""Select sequences before inspecting their images/GT/results; no data download or evaluation."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;SHARED=ROOT/'shared_yolov8_motion';OUT=HERE/'results'
VAL='0004 0005 0007 0010 0014 0018 0019 0025 0026 0030 0034 0035 0041 0043 0047 0058 0063 0065 0073 0077 0079 0081 0090 0094 0097'.split()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=True);names=['dancetrack'+v for v in VAL];selected=sorted(names)[:3];assert selected==['dancetrack0004','dancetrack0005','dancetrack0007']
 source=json.loads((SHARED/'rollout_data_v31/results/plan.json').read_text());models=[]
 for folder,label in [('association_ranker_v29','V29_uniform'),('rollout_data_v31','V31_rollout_data')]:
  root=SHARED/folder;entries=json.loads((root/'results/models_frozen.json').read_text())
  for e in entries:assert sha(e['path'])==e['sha256'];models.append(dict(method=label,seed=e['seed'],path=e['path'],sha256=e['sha256']))
 components=[dict(name='frozen_YOLO_detector',**source['frozen_detector']),dict(name='frozen_OSNet',path=source['encoder']['path'],sha256=source['encoder']['sha256'])]
 for c in components:assert sha(c['path'])==c['sha256']
 code=[SHARED/'rollout_data_v31'/n for n in ['network.py','tracker.py','features.py']]+[SHARED/'resolution_v12/infer_res.py',ROOT/'neural_recovery_reid/encoder.py',ROOT/'neural_recovery_reid/vendor/osnet.py',ROOT/'modular_bytetrack/kalman.py',ROOT/'modular_bytetrack/assignment.py',ROOT/'modular_bytetrack/lost_size_study/matching_geometry.py',ROOT/'modular_bytetrack/lost_size_study/size_tracker.py']
 plan=dict(date='2026-12-06',status='sequences_selected_not_downloaded_not_evaluated',dataset='DanceTrack',official_split='public validation',our_role='locked external domain-shift test subset;NOT official hidden test or full25sequence benchmark',selection_rule='First3sequenceIDs in sorted official validation seqmap;fixed before image inspection,GT inspection or metric evaluation',selected_sequences=selected,reserve_sequences=[n for n in names if n not in selected],all_official_validation_sequences=names,selection_based_on_performance=False,
 unseen_scope='No DanceTrack references in custom local research code/results scan,only generic vendor references to other datasets. No locally downloaded DanceTrack detected. This establishes untested in this project,not universal proof of absence from all third-party pretrained data.',
 sources=dict(repository='https://github.com/DanceTrack/DanceTrack',project='https://dancetrack.github.io/',seqmap='https://raw.githubusercontent.com/DanceTrack/DanceTrack/main/dancetrack/val_seqmap.txt',publisher_download='https://huggingface.co/datasets/noahcao/dancetrack/blob/main/val.zip'),
 download=dict(url='https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/val.zip',published_size='4.21GB',sha256='90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c',source_revision_label='a0ba42a',not_downloaded=True,extract_only_selected_sequences=True),
 local_dataset_root=str(ROOT.parent.parent/'data/external/dancetrack'),models=models,components=components,controls=['own_IoU_KF_deterministic','V29_uniform_all3seeds','V31_rollout_data_all3seeds'],source_code_sha256={str(p):sha(p) for p in code},
 fixed_settings=dict(input_resolution=640,detector_score_floor=.1,NMS_IoU=.7,high_score_threshold=.6,high_IoU_gate=.3,low_IoU_gate=.5,appearance_prior_cosine=.8,no_match_bias=0,retention='original int(seqinfo_fps) rule',FPS='read seqinfo.ini,do not tune or hardcode MOT17fps',frames='all frames of each selected complete sequence;no skip/truncation',gallery='original high-only EMA',same_cached_detections_and_OSNet_for_all_methods=True),
 metrics=['HOTA','DetA','AssA','IDF1','FP','FN','IDSW','Frag'],evaluation='Official DanceTrack-compatible TrackEval HOTA/CLEAR/Identity;combine rawsequence statistics via evaluator,not mean frame-chunk scores;report persequence and combined;all3MLPseeds,not bestseed',
 restrictions=['No train/early-stop/calibration/threshold/seed/architecture selection using these3sequences','Freeze checkpoints+code+settings before first inference','No visibility-stratified claim from constant lastGTcolumn;DanceTrack MOT-like placeholder1 is not MOT17visibility','No public-test/leaderboard claim from this3sequence public-validation subset','If results guide new design,these3become development data;use untouched reserve22for subsequent confirmatory evaluation'],
 limitations='3lexicographic sequences are a small predeclared subset,not guaranteed representative or independent people;uniform appearance/diverse motion stresses domain transfer. Publisher saysGTpublic;per-file GT integrity and completeness pending download.',license='Official agreement:non-commercial research;annotationsCCBY4.0;see publisher for full terms')
 target=OUT/'holdout_plan.json'
 if target.exists():assert json.loads(target.read_text())==plan
 else:target.write_text(json.dumps(plan,indent=2))
 (OUT/'official_val_seqmap_normalized_snapshot.txt').write_text('name\n'+'\n'.join(names)+'\n');(OUT/'selected_seqmap.txt').write_text('name\n'+'\n'.join(selected)+'\n');(OUT/'reserve_seqmap.txt').write_text('name\n'+'\n'.join(plan['reserve_sequences'])+'\n');(OUT/'freeze_lock.json').write_text(json.dumps(dict(plan_sha256=sha(target),selected_seqmap_sha256=sha(OUT/'selected_seqmap.txt'),checked_before_download=True),indent=2));print('HOLDOUT SELECTED AND MODELS HASH-LOCKED',selected)
if __name__=='__main__':main()

from pathlib import Path
import sys,json,csv,hashlib,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';SHARED=ROOT/'shared_yolov8_motion'
sys.path.insert(0,str(ROOT/'safe_recovery_enrichment_v74'))
import common as c
sys.path.insert(0,str(ROOT/'learned_safe_recovery_v73'));sys.path.insert(0,str(HERE))
sha=c.sha;save=c.save;write=c.write;module=c.module

def freeze():
 p=c.verify();seed=20261201;checkpoint=ROOT/'yolo_epochs_v59/results/models/e04'/f's{seed}'/'final.pt';paired=[x for x in p['cached_E4'] if x['seed']==seed];assert all(x['detector_sha256']==sha(checkpoint) for x in paired)
 d=dict(task='V82 single-seed matched shared-feature motion pilot starting E4; actual motion gradients to YOLO',seed=seed,predeclared_single_seed=True,initial_detector=str(checkpoint),initial_detector_sha256=sha(checkpoint),train_boundaries=p['train_boundaries'],scenes=p['train_scenes'],train_pairs_per_scene=16,validation_pairs_per_scene=4,gaps=[1,2,4,5],training_resolution=640,inference_resolution=640,epochs=2,checkpoint='Fixed final epoch2 for both arms, no validation checkpoint or alpha search',arms=['frozen_motion','joint_motion'],trainable_YOLO_layers=[9,15,18,21,22],frozen='Other YOLO parameters; all BatchNorm running stats/counters; DFL integral. OSNet and V71 fixed.',lr_YOLO=1e-5,lr_motion=.001,weight_decay=.0001,optimizer='AdamW',motion_weight=1.,loss='Ldet per image + SmoothL1(normalized displacement). Frozen arm optimizes only motion head; joint arm optimizes both YOLO subset and motion head. No current GT is a forward argument, only loss target.',architecture='YOLOv8n shared P3 stride8 → bilinear3x3mean64D ROI per previous/current frame at 2x previous box → L2 normalize → [old,new,new-old]192D LayerNorm + previous centre/size/dt5D →197→64ReLU→32ReLU→2; displacement=2tanh(logits) in previous-box WH units. Same head and detector initial state/batch order across arms.',tracking='V71 baseline E4 vs frozen_motion; joint_detector (same new detector, motion off) vs joint_motion. Fresh YOLO+OSNet for joint detector, exact-checked E4 cache for frozen descriptor reuse. Track full04/05/11fromframe1; evaluate suffixes. Fixed alpha=.25, apply only confirmed retained lost tracks with missinggap1..4 (elapsed2..5); adjust matching-prediction centre only, not KF state/covariance, sizes, output predictions, or scores. No new recovery/IoU rules. No V81 model.',selection='All four methods reported; no tuning from outcome. Promote neither learned system unless FNlower,IDSW/FP/Fragnotmore,IDF1/HOTAnotlower vsV71 on same development validation. One seed only; no independent/generalization claim.',scope='This does implement shared-feature joint gradients, but is not end-to-end differentiation through NMS/Hungarian/Kalman/IDF1/HOTA. Training previous ROI uses GT teacher forcing; inference uses past track boxes. Person-only MOT detection labels; ignore regions not masked; validation is reused. No09/13/V67access; no fusion/Mahalanobis.',sources={str(SHARED/f):sha(SHARED/f) for f in ['model.py','data.py']},tracker_sources={str(ROOT/f):sha(ROOT/f) for f in ['learned_safe_recovery_v73/tracker.py','neural_recovery_reid/encoder.py','neural_recovery_reid/weights/osnet_x0_25_msmt17.pth']},parent_plan_sha256=sha(c.OUT/'plan.json'),cached_inputs=paired,models=[x for x in p['models'] if x['seed']==seed],code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['run82.py','report82.py','verify82.py']})
 if (OUT/'plan.json').exists():return verify()
 save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_data_and_training=True));return d

def verify():
 d=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];c.verify();assert sha(c.OUT/'plan.json')==d['parent_plan_sha256'];assert sha(d['initial_detector'])==d['initial_detector_sha256']
 for k in ['sources','tracker_sources']:
  for f,h in d[k].items():assert sha(f)==h
 for f,h in d['code'].items():assert sha(HERE/f)==h
 return d

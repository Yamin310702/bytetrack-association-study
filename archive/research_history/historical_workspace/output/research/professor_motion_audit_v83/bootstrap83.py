from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V82=ROOT/'shared_feature_joint_v82';sys.path.insert(0,str(V82));import bootstrap82 as b
save=b.save;write=b.write;sha=b.sha;module=b.module

def freeze():
 p=b.verify();d=dict(task='Professor priorities: pre-association centres vs GT, computation scopes, pinned official ByteTrack',seed=p['seed'],no_training=True,checkpoint=str(b.OUT/'models/joint_motion/final.pt'),checkpoint_sha256=sha(b.OUT/'models/joint_motion/final.pt'),V82_plan_sha256=sha(b.OUT/'plan.json'),scenes=p['scenes'],boundaries=p['train_boundaries'],inputs=[dict(arm=a,scene=scene,path=str(b.OUT/'cache'/a/f'{scene}.npz'),sha256=sha(b.OUT/'cache'/a/f'{scene}.npz')) for a in ['frozen_motion','joint_motion'] for scene in p['scenes']],paired_prediction='Same live V82 track histories, before matching: own XYWH KF, shadow original ByteTrack XYAH KF, neural displacement, actual .75ownKF+.25neural. Confirmed-lost missinggap1..4 only. Labels computed OFFLINE; require last2 observed boxes and gallery to map uniquely to same GT. Current valid GT with sameID may be invisible; report visibility and gap separately. Exclusions counted, no GT used to decide tracker.',timing='CPU1thread. Instrument YOLO/P3+decode, correction head, own tracker with cached OSNet descriptors. First10validation frames per scene also fresh OSNet exact probe: component sum includes imageprep,YOLO,OSNet,motion,tracker but excludes offline GT audit/bookkeeping. No claim cached tracker FPS is full-system FPS. Shadow KF not charged to deployed model. Core KF vs MLP microbench separately with fixed counts, repeats and warmups.',official='Pinned d1bf0191adff59bc8fcfeaa0b33d3d1642552a99 reference source, only deprecated NumPyfloat compatibility. Official E4 and Official Joint on identical cached original-pixel detections as V71/V82. Track_thresh.6 low>.1 birth.7 match_thresh.9 from archived settings, buffer=fps (args30/frame_ratefps),mot20False. img_info==img_size==originalHW so scale=1. No area/aspect wrapper filter. Tracker-only timings, sameCPU1,no detector/ReID runtime charged. This is association control, not reproduction of full YOLOX benchmark.',paper='User attached arXiv2110.06864v3, local14pages. Published V100/MOT17test scores are context only; never rank them against ownCPU/04-05-11development numbers.',selection='No hyperparameter selection. All3scenes and allpairedqueries reported. Plots: deterministic most-observed(scene,GT,track) per scene; raw query CSV retained; exclude ambiguous source histories with reason. No09/13orV67. Do not claim missing-frame gap is occlusion length.',code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['report83.py','verify83.py','run83.py']})
 if (OUT/'plan.json').exists():return verify()
 save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_audit=True));return d

def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];b.verify();assert sha(b.OUT/'plan.json')==p['V82_plan_sha256'] and sha(p['checkpoint'])==p['checkpoint_sha256']
 for f,h in p['code'].items():assert sha(HERE/f)==h
 return p

def official():
 return module('v83_pinned_official',ROOT/'official_replay/run.py')

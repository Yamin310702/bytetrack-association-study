from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'joint_allocation_v122'));import common122 as source
save=source.save;write=source.write;sha=source.sha;module=source.module
CONFIGS={'noop_b010':dict(mode='fixed',beta=.1),'fixed_b005':dict(mode='fixed',beta=.05),'confidence_only':dict(mode='confidence'),'overlap_only':dict(mode='overlap'),'confidence_overlap':dict(mode='joint',power=1),'confidence_overlap_sq':dict(mode='joint',power=2)}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 old=source.verify();p={k:old[k] for k in ['scenes','train_end','frames','seeds','primary_seed','models','biases','inputs','cache','checkpoint','rank_checkpoint','archives','excluded','checkpoints']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),step=4,configs=CONFIGS,eligible=['confidence_only','overlap_only','confidence_overlap','confidence_overlap_sq'],diagnostic_default='confidence_overlap',
 objective='Confidence/overlap-aware EMA only, preserving original V95 two-stage/high-first priority. No adaptive appearance weighting, joint allocation, eligibility/TTL/gate changes or new training.',
 baseline='Original tracker84 and V95Stream both write EMA only on birth/high/confirmation; low and recovery observations already do NOT write. Preserve this eligibility. Apply beta changes only when previous EMA exists. First valid descriptor initializes memory unchanged, even if low quality; raw last-high vector/high reference list,history,ready rules and write-event timestamps remain unchanged. Timestamp means last eligible event, not last nonzero EMA coefficient.',
 formula='Baseline e=normalize(.9*e_old+.1*v). Let c=clip((score-.6)/.4,0,1), o=max over OTHER highscore(score>=.6) person boxes intersection/own_area, notIoU/notGTocclusion. Confidenceonly beta=.1c; overlaponly beta=.1(1-o); joint beta=.1c(1-o); jointsq beta=.1c(1-o)^2. Fixed.05 diagnostic isolates slowerEMA; fixed.1noop mustexactlymatchbaseline. beta0 preserves previousEMA bit-exact. No low-score writes introduced. Same rule used in early association gallery and V95Stream relink EMA.',
 isolation='Only existing-vector EMA coefficient changes in generated isolated copies. Matching costs/networks,inputnormalization,high/low/recovery/confirmation order,rawhighfeatures,V95queries/biases/actioneligibility,YOLO,OSNet,V82motion,Kalman,EMAwriteeligibility and modelweights fixed. Descriptors/galleries may change causally with new matches; rules fixed. No bank/crop rejection/last-high suppression mixedin.',
 selection='Fourqualityrules eligible. One globalrule must pass every scene AND combined forALL3seeds:FN<=same-seedV95,IDSW<=same-seedV95,IDF1>=same-seedV95;strictprimaryseed3combinedIDSWlower. FP,HOTA,Frag andeveryregressionreported. Amongpassing prioritize lowerprimaryIDSW,largerminimumIDF1delta,earliereligiblelistorder(simplercomponentfirst). ElseOFFretainV95. No extra coefficient/exponent/overlap/cutoff fitting after outcomes.',
 scope='Only original974MOT17TRAINprefixes04<=367,05<=292,11<=315. No DanceTrack images/GT/inference/tuning,especially0016/0020. Same-sceneOOFV95relinkheadsonly; upstreammodels alreadytrained/developedhere. Notindependenttest;noneural/backproptraining.',
 replay='FreshsharedfrozenYOLO/P3 exactcachecheck everyframe;cachedOSNet. EacharmusesowncausalKF/motion/EMA/history/Stream/Decoder. All3V95seeds share rawarm onlybecausepublicaliasesneverfeedback. OriginalrawV82+3V95controlsand3weight.1noopsmustexactlyreproducearchives. Tracker/StreamEMAshouldbeidenticalforeachIDeveryframe,includingnoops. Models/buffersfrozen.',
 evaluation='LockpredictionsbeforeGT. Nativefull-sequenceFN/FP/IDSW/IDF1/HOTA/Frag,independentIDTPchecks. Allsetting/seed/sceneresults;nochunkmetricaveraging. GTcrop contamination audit onlyafterselectionlock; unknown remainsunknown.',
 source_plan_sha256=sha(source.OUT/'plan.json'),dependencies={str(f):sha(f) for f in [ROOT/'appearance_memory_v84/tracker84.py',ROOT/'frozen_validation_v96/features96.py',ROOT/'frozen_validation_v96/decoder96.py',ROOT/'shared_feature_joint_v82/infer82.py',ROOT/'epoch4_adaptive_fusion_v66/fusion.py',ROOT/'quality_memory_bank_v114/bank114.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 assert p['frames']==974 and not set(p['scenes'])&set(p['excluded']);save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_any_trial=True));return p
def verify():
 source.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(source.OUT/'plan.json')==p['source_plan_sha256']
 for f,h in p['dependencies'].items():assert sha(f)==h
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p

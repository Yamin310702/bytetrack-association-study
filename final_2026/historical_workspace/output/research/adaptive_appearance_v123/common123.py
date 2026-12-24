from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'joint_allocation_v122'));import common122 as source
save=source.save;write=source.write;sha=source.sha;module=source.module
CONFIGS={'noop_w1':dict(mode='fixed',weight=1.),'fixed_w05':dict(mode='fixed',weight=.5),'fixed_w0':dict(mode='fixed',weight=0.),'adaptive_t005':dict(mode='adaptive',tau=.05),'adaptive_t010':dict(mode='adaptive',tau=.1),'adaptive_t020':dict(mode='adaptive',tau=.2)}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 old=source.verify();p={k:old[k] for k in ['scenes','train_end','frames','seeds','primary_seed','models','biases','inputs','cache','checkpoint','rank_checkpoint','archives','excluded','checkpoints']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),step=3,configs=CONFIGS,eligible=['adaptive_t005','adaptive_t010','adaptive_t020'],diagnostic_default='adaptive_t010',
 objective='Training-free adaptive EXPLICIT appearance-prior weighting, retaining exact original V95 high->adjacentlow->recovery->confirmation priority. No V122 joint matrix/stealing guards used.',
 formula='For each unchanged stage and original valid appearance mask: row/column top1-top2 cosine margins; reliability=clip(margin/tau,0,1). If fewer than2valid alternatives, that direction reliability1 (preserve baseline rather than invent discriminativeness). w_ij=min(rowReliability_i,columnReliability_j). Invalid/forbidden edges unaffected. OriginalR=A+L, A=log(cos/.8), L=frozen candidate-minus-no_match residual. NewR=w*A+(1-w)*G+L, G=log(IoU/originalstage_min). Original MLPinputs,learned appearance dependence and residual remain unchanged. This is not appearance removal from the entire network.',
 control='Frozen V95control plus exactweight1noop. Fixedweight.5/0 are nonselectable diagnostic controls for constant fusion vs adaptation. All6settings reported. No change to IoU gates,stage pools/order,confirmation,TTL,birth,EMA,motion,YOLO,OSNet,V95decoder,biases or any weights. Original no-match reward0/dummies retained. Weighting may raise previously negative rewards; audit those flips, not assume safety.',
 selection='Only3adaptive taus eligible. One globalsetting must pass every scene AND combined forALL3seeds:FN<=same-seedV95,IDSW<=same-seedV95,IDF1>=same-seedV95;primaryseed3 strictcombinedIDSWreduction. ReportFP,HOTA,Frag andallregressions. Amongpassing prioritize lowerprimaryIDSW,largerminimumIDF1delta,smallertau(morebaseline-like). ElseOFFretainV95. No additionaltau,rule,epoch,seed orweight fitting after outcomes.',
 scope='Only original974TRAINprefixes04<=367,05<=292,11<=315; repeateddevelopment, notindependenttest. V95relinkheadsame-sceneOOFonly,notwholepipelineOOF. No DanceTrack images/GT/inference/tuning,especially0016/0020. No additional neuraltraining. No whole-paperDeepOCSORTreproduction.',
 references=[dict(title='Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification',url='https://arxiv.org/abs/2302.11813',role='Conceptual inspiration for appearance discriminativeness only; our normalized min row/column blend is a custom V95 adaptation, not an exact algorithm reproduction.'),dict(url='https://github.com/GerardMaggiolino/Deep-OC-SORT',role='Official repository; no external implementation is imported into the experimental tracker.')],
 replay='FreshsharedfrozenYOLO/P3 checkedbitexactagainstV82cache. EachrawarmhasOWNcausalKF,motion,EMA,StreamandV95decoder. All3V95seeds share onlyrawarm becausealiasdecodersneveraffectrawstate. ControlrawV82+3V95andweight1noop3V95mustexactlyreproduceV119predictions. Allweights/buffersunchanged. Originaltracker84 is imported unchanged, only memory_policy callback changes explicitreward.',
 evaluation='LockallpredictionsbeforeGT. Nativefull-sequenceFN/FP/IDSW/IDF1/HOTA/Frag;independentglobalIDTPchecks. Same-statestagepaircomparisonsdiagnostic,notfullbaselinecounterfactualtrajectories. No framechunkmetricaveraging.',
 source_plan_sha256=sha(source.OUT/'plan.json'),dependencies={str(f):sha(f) for f in [ROOT/'appearance_memory_v84/tracker84.py',ROOT/'shared_yolov8_motion/rollout_data_v31/features.py',ROOT/'frozen_validation_v96/features96.py',ROOT/'frozen_validation_v96/decoder96.py',ROOT/'shared_feature_joint_v82/infer82.py',ROOT/'epoch4_adaptive_fusion_v66/fusion.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 assert p['frames']==974 and not set(p['scenes'])&set(p['excluded']);save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_any_trial=True));return p
def verify():
 source.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(source.OUT/'plan.json')==p['source_plan_sha256']
 for f,h in p['dependencies'].items():assert sha(f)==h
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p

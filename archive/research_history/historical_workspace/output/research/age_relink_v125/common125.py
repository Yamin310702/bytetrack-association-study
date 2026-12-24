from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'joint_allocation_v122'));import common122 as source
save=source.save;write=source.write;sha=source.sha;module=source.module
CONFIGS={'noop_1s':dict(seconds=1.,slope=None),'retention_2s_only':dict(seconds=2.,slope=None),'age_1s_s005':dict(seconds=1.,slope=.05),'age_2s_s0025':dict(seconds=2.,slope=.025),'age_2s_s005':dict(seconds=2.,slope=.05)}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 old=source.verify();p={k:old[k] for k in ['scenes','train_end','frames','seeds','primary_seed','models','biases','inputs','cache','checkpoint','rank_checkpoint','archives','excluded','checkpoints']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),step=5,configs=CONFIGS,eligible=['age_2s_s0025','age_2s_s005'],diagnostic_default='age_2s_s005',
 objective='Online age-dependent relinking with passive expired-source memory, preserving V95raw two-stage tracker/TTL. No additional training or steps2-4 modifications.',
 scope='Only original974TRAINprefixes04<=367,05<=292,11<=315,all3frozenV95OOFrelinkseeds. No DanceTrackimages/GT/inference/tuning,including0016/0020and allotherexcludedscenes. RepeatedTRAINdevelopment,notindependent/wholepipelineOOFvalidation.',
 retention='Original rawtrackerTTLfps and allrawmatching remainunchanged. At expiry,deepcopyconfirmedsource intoPASSIVEarchive; advance itsKalmanfilteronceperfutureframe,hold observedsize; retainatmost2fpsmissingframes. Neverreviveitintoactivepool,neveremitpredictedboxes. OriginalStreamhist/galleryretained; archiveonlyextendsrelinkcandidateprestates/predictions. Gap>originalTTL usesKFonly; no extrapolatedfutureGT/image. No maximumlowgap/birth/confirmationchanges.',
 guard='g=(frame-last_seen-1)/fps,notGTocclusion. Fororiginallyeligiblecandidate j, a=min(EMAcosbirth,EMAcoscurrent). competitor=max(.8,eligibleotherold-sourcesamequerya,eligibleothernew-querysameoldsourcea). Require a-competitor>=slope*g,thenoriginalV95candidate-minus-no_match/bias/globalone-to-one/collisionguard. Guardonlyactionmask;neuralpair/queryfeaturecontextretainedfromBEFOREguard. Expandedpoolrecomputesoriginalfeaturesnaturally. Floor.8 fromexistingappearanceprior;no tuningonGT.',
 controls='Exact1secondno-op;2secondretentionwithoutguarddiagnostic;1secondageguarddiagnostic. Onlytwo2secondageguards selectable. Sameboxes/scores,originalEMA/allmodelweights,rawstates/fps. Relabelingcanstillalteridentity-awareCLEARmatching,soFN/FParemeasurednotassumedinvariant.',
 selection='Oneage2srulemustpassALL3seedsEVERYsceneANDcombinedFN<=same-seedV95,IDSW<=V95,IDF1>=V95;strictprimarycombinedIDSWlower. ReportFP/HOTA/Fragallregressions. Amongpassing lowerprimaryIDSW,largerminimumIDF1delta,largerslope. ElseOFFretainV95. Noextraretention/slope/floor fittingafteroutcomes.',
 replay='FreshfrozenYOLO/P3 exactcheckallframes,cachedOSNet. OneoriginalcausalV82rawtracker(sharedbecauseonlypublicIDdecoderchanges),stockandextendedStreams,eachconfig+seedindependentaliasDecoder. ControlrawV82and3V95plus3nooppredictionsmustexactarchives. Weightbufferstatesunchanged. PredictionslockedbeforeGT,nativecombinedmetrics,independentIDTPchecks.',
 source_plan_sha256=sha(source.OUT/'plan.json'),dependencies={str(f):sha(f) for f in [ROOT/'appearance_memory_v84/tracker84.py',ROOT/'frozen_validation_v96/features96.py',ROOT/'frozen_validation_v96/decoder96.py',ROOT/'shared_feature_joint_v82/infer82.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_any_trial=True));return p
def verify():
 source.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(source.OUT/'plan.json')==p['source_plan_sha256']
 for f,h in p['dependencies'].items():assert sha(f)==h
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p

from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'selective_guard_override_v139'));import common139 as parent
import common131 as legacy
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
MODES=['continuation','enriched']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();t=json.loads((parent.OUT/'training_complete.json').read_text());p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','warmstarts','trained_models']};files=[parent.OUT/f for f in ['data_lock.json','training_complete.json','tracking/train/metrics.csv','tracking/full_train/metrics.csv']]
 files += [Path(r['path']) for r in json.loads((parent.OUT/'data_lock.json').read_text())['files']]
 files += [legacy.OUT/'probe_features'/f'{r["scene"]}.pkl.gz' for r in p['inputs']]+[data.parent.OUT/'tracking/mining/CLEAR_matches.csv']
 for phase in ['train','full_train']:
  for seq in p['scenes']:
   for seed in p['seeds']:
    for mode in ['V129','V138','selective_override']:files.append(parent.OUT/'tracking'/phase/'MOT17/trackers'/f'{mode}_s{seed}'/'data'/f'{seq}.txt')
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=MODES,override_warmstarts=[dict(seed=r['seed'],scene=r['held_scene'],path=r['model'],sha256=r['sha256']) for r in t['checks']],collection=dict(target_stride=5,new_gap_seconds=[.5,.75,1.25,1.75],prelabel_cap_per_scene_per_gap=96,positive_cap_per_scene_per_gap=16,positive_cap_per_GT_per_gap=2,hard_negatives_per_positive=2,negative_only_cap_per_scene_per_gap=16),optimizer=dict(additional_updates=200,lr=.001,weight_decay=.0001,clip=5),permission_threshold=.90,
  objective='MoreTRAIN-onlyverifiedcanonical-priorguard-overrideexamples;finetuneONLYV1391185parameterhead. Matchednatural-onlycontinuationvs+newcanonical-dropoutdata. Nosyntheticphysicalidentitylabelsmisrepresentedassafeactualprioractions.',
  collection_protocol='NaturalV139collectionalreadyexhaustsavailablequeryevents. ReuseunlabeledGT-freeV131inventoriesgaps1/1.5/2sPLUSnewdeterministicobservation-dropoutinventories.5/.75/1.25/1.75s,targetstride5,ownerblind96pervideo/gap. Sourcehistory/gallery/KFfreezeatf-gap-1;twoactualconsecutivecurrenthighdetectionsformvirtualbirth. Allshadow sourceslost. SamecausalContext64andV13972builder. NewKFpredictioncachedpercut/target,nevermodifyoriginalfilters. LockallrawfeaturesBEFOREGTjoin. ThesearecounterfactualTRAINaugmentations,NOTnewnaturalocclusionepisodes; reportseparately.',
  verification='CurrenttwoGTownersmustknownsame. PositiveonlyALLlast12+2highsourceownersknownsamecurrentGT,sourceoldID==latestNATIVErawGTpriorstrictlybeforevirtualbirth,andno nativeoldIDmatchtoanotherGTbetweenfreezeandbirth. Same-personwrongprior known0;knownmixedsource0;cleanotherperson0;unknownmasked. Unknownrealframe283/286/788labelsUNCHANGED. Canonicalpriorandnohandofftestedoffline,neverNNfeatures. Conditionalsimulationlabeldoesnotguaranteesafetyinrealglobalaliases.',
  enrichment='Eachseed/heldvideo: excludeWHOLEheldvideobeforefeaturemining/training. FrozenV139base/person/continuityscoreallverifiedother9probequeries. RetainpositiveONLYifE&A0<=0<Af (actualguard-veto/fused-positive) withcanonicalverification. Forpositivequeryselecttop2knownunsafeA0<=0byAf;preferactual-scopeunsafe. Alsoretainnegative-onlyquerieswithactualscopeunsafe,max16pervideo/gap. Poscap16pervideo/gap,2perGT/gap,deterministichashcaseordering. AllcandidatefeaturescomputedbeforeGTselection; nonselectedlabelsnotused. No minimumquotaforcedbyrelaxingverification; reportshortfall.',
  training='BotharmsstartEXACTsameV139headperfold,freezeV139normalizersandalloldmodels. Same200additionalAdamWupdates. Continuation=originalnaturalV139loss. Enriched=same+1*samequery/classbalancedBCE/blockedconditionalBCE/rankingobjectiveonnewverifiedselecteddropoutdata. Knownnegativehardweight3;unknownmasked. Finalupdate200fixedbeforetraining,threshold.90unchanged,novalidation/checkpointselection. Recordreal/syntheticuniqueevents/GTkeysandcounterfactualsourcepast-onlyassertions.',
  comparison='PRIMARYcompleteTRAIN04/05/11(1050/837/900=2787frames),samefrozendetector/rawtracks. ORIGINAL974prefixcomparisonretainedasregressionguard. V129/V138/V139freshfullreplayprefix/arraysmustexactarchives. Bothnewarmsall3seeds. Lockpredictions/modelhashesbeforenativewhole-sequenceFN/FP/IDSW/IDF1/HOTA/Frag/IDTP. No independentclaim: repeateddevelopment,allnewheadfitswholevideoexcluded.',
  success='NewfullTRAINprimaryscopeexplicitlychosenbeforecollectionbecausesparse974prefixopportunities. EacharmmustEVERYscene+combinedALL3seedsFN<=,IDSW<=,IDF1>=V138(tol1e-9)ONBOTHfullandprefixscopes,strictfullcombinedIDSWlowerinATLEASTONEpairedseed,nootherseedregression,andactualf62new17->old6acceptedALL3. CompareV139also;reportV129. DoNOTsumseedsasindependent. Preferenrichedonlyifpassesandmatchedcontinuationdoesnotexplaingain; otherwisereportmatchedbenefit/nodatagain. No threshold/epoch/weightadjustmentafterresults,noprotectedtest.',
  scope='RegisteredTRAINMOT7andDance0001/0002/0006only. No0016/0020orotherprotected/comparisondata. RawGTforverificationonlywithinTRAIN;imagesnotneeded. No naturalunknownlabelconversionfrommetrics;nocase/frame-IDruntimeblocks. No automaticdeployment/refit.',
  input_hashes={str(f):sha(f) for f in files},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['selective_guard_override_v139/features139.py','selective_guard_override_v139/adapter139.py','selective_guard_override_v139/model139.py','selective_guard_override_v139/train139.py','long_gap_preservation_v131/collect131.py','recovery_failure_audit_v43/labels.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_collection_verification_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changedafterfreeze')
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p


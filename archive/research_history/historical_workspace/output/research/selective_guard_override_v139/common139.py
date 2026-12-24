from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'person_nomatch_guard_v138'));import common138 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','warmstarts','trained_models']}
 files=[parent.parent.parent.OUT/'natural_examples.pkl',parent.OUT/'tracking/train/metrics.csv',parent.OUT/'guard_result.json']+[data.OUT/'features'/f'{r["scene"]}.pkl.gz' for r in p['inputs']]
 for seq in p['scenes']:
  for seed in p['seeds']:
   for mode in ['V129','no_match_guard','V137_frozen']:files.append(parent.OUT/'tracking/train/MOT17/trackers'/f'{mode}_s{seed}'/'data'/f'{seq}.txt')
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=['V129','V138','V137_frozen','selective_override'],optimizer=dict(updates=200,lr=.001,weight_decay=.0001,clip=5),permission_threshold=.90,
  objective='TrainONE1185parameterselectiveoverrideMLPforV138guard,freezeALLpreviousmodels. Training-onlyverifiedsafepriorrel-linksandhardnegatives. No GT/frame-ID runtime exception, no synthetic identity positives misrepresented as verified prior actions.',
  collection='Each(seed,held04/05/11) usesitsfrozenV129/base/personmodelandV138causaldecoder overOTHER9fullregisteredTRAINvideosonly. Beforeeachdecision, collectonlyeffectiveeligiblecandidates(originalstructural+aliasrules),pureGT-freefeaturesfirst,lockall9rawfeaturefilesbeforelabeljoin. No heldvideo replayforfitting; entirevideoexcluded. Original635queriesavailableacross10TRAINvideos; no syntheticprobeactionlabels. Unknownfeaturesusedonlynormalization,nevernegative supervision.',
  features='72inputs:existingcontext64normalizedwithfrozenV129cm/cs+8current-sceneGT-freeextras[A0,Af,tanh(person),sigmoid(V129risk),A0-max(0,bestothereffectivequerycandidateA0),Af-max(0,bestothereffectivequerycandidateAf),A0-max(0,otherquerysamesourceA0),Af-max(0,otherquerysamesourceAf)]. Extrasmeans/std fittedOTHER9effectiveeligibleinputs(inclunknown),std>=.05,clamp8. Samebuildercollection/inference. No GT IDs/labels/future/frameIDinputs.',
  labels='JoinoriginalV135NATURALextendedlabelsafterfeaturelock. Safe1onlystrictverified_prior_relinklabel1ANDtail12source_conflict!=1. Originalknownlabel0 remainsunsafe0(inclwrong-person,sourceconflict,same-personwrong-prior). Positiveconflictedtailmasked,unknown-1masked. MetadataIDsonlyjoin/diagnosis. No conversionofScene05f283/286unknownsusingCLEARoutcomes. Countprimaryeligibleall,A0<=0subset,andactualoverrideA0<=0<Afseparately; safepriorpositiveedgesareauxiliaryevidencenotactualnewrecoveryexamples.',
  architecture='Context72->16ReLU->1safelogit,1185trainableparameters; finalweightszero,bias0. Sigmoid=.5atinitbelowfixed.90=>exactV138closedgate. Onlythisheadtrainable; no source/person/base/no-match/norm updates. ScalarpermissionONLYonE&A0<=0&Af>0; ifp>=.90restoreunmodifiedfusedscore,elseV138guardscore. A0positivecandidatesunchangedmechanically; originaldecoder/alias/collisionrulesstillapply. .90isfixedoperatingpoint,notcalibrated90%certainty.',
  loss='Query-balanced,class-balancedBCE(allknowneligible),knownnegativehardweight3fororiginalhard_negativeORactualoverridescope. Add.5conditionalBCEonA0<=0knownsubsetONLYifbothclassesexist; add.5same-querypositive-vs-negativeheadlogitrankinghinge.25. No unknown/probe loss, no teacherweightsrefit. Fixed200fullbatchAdamWupdates; finalupdate200preselected; no heldloss/metricscheckpointselection/thresholdsweep. Ifallknownsafequeries<5orunsafequeries<5,storeclosed-gateunsupportedfoldratherthanclaimtrainingwithnosupport. Reportactualoverridesafequerycountsandmissingcoverageevenifbroadtrainingpossible.',
  comparison='Original974TRAINprefixframes04=367,05=292,11=315;3seeds. FreshV129/V138/V137referencearraysmustexactarchives. InitialclosedoverridecontrolmustexactV138. Onefinalselectivemodelperfold/seed. Lockallmodel/predictionfilesbeforenativecompleteprefixFN/FP/IDSW/IDF1/HOTA/Frag/IDTP. Reportall-scene/all-seedandf62retention; no poolingseedsasindependentdata.',
  success='PassonlyifEVERYscene+combinedALL3seedsFN<=,IDSW<=,IDF1>=BOTHV129andV138(tol1e-9),primaryseedcombinedIDSWstrictlylowerthanBOTH,andf62new17->old6actualacceptedALL3seeds. Alsoreportnoninferiorityandany-seedIDSWgainwithoutcallingfullsuccess. Ifnone,retainV138/V129reference,nofull-datarefitorrethreshold. No settingchangesafterresults.',
  scope='OnlyregisteredTRAINMOT7andDance0001/0002/0006. NoDance0016/0020orotherprotected/comparisonimage/GT/inference/tuning. Repeateddevelopment,newheadvideoexclusiononly,notindependentwholepipelinevalidation. No frame-IDblockruntime, no correctionofunknowntraininglabels.',
  input_hashes={str(f):sha(f) for f in files},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['person_nomatch_guard_v138/adapter138.py','frozen_continuity_margin_v137/model137.py','separate_identity_continuity_v135/model135.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_collection_label_join_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changedafterfreeze')
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p


"""Controlled V129-correct-action preservation; no held-video teacher fitting."""
from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'anchor_long_gap_preservation_v132'));import common132 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
MODES=['V95_guard','V129_mask','V129_distill']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 old=parent.verify();p={k:old[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','original_V95_models','warmstarts']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=MODES,optimizer=dict(epochs=60,lr=.001,weight_decay=.0001,clip=5),distill_weight=5.,
  objective='Replace inherited V95-actionprotection with frozenV129causalGTverifiedcorrect-actionprotection. Fixed3arms: exactV132V95guardcontrol; V129mask-only; V129mask+teacher-risklogitdistillationweight5. Same2226parameters,features,916anchorprobes,normalizers,4sigmoidpenalty,strength1,baseV127/no_match/bias/rawtracker/EMA/YOLO/OSNet. No newfeatures or source-purityruntimegate.',
  teacher_collection='For each(seed,heldvideo), replayitsfrozenV129modelcausallyoverOTHER9TRAINvideosonlywithoriginal2sStream/aliasDecoder. Actionmustsurvivecurrentcollisionguard. OfflinejoinexistingstrictGTactionlabel1; label0andunknownexcluded,nocorrectiontolabels. Protectactualverifiedteacheredgesonly,nocase/frameIDexceptions. Recordallaccepted/correct/wrong/unknownandlonggapcounts. TeacherinputpredictionGT-free; labelsverifyoffline.',
  loss='SameV132naturaloldobjective+decisionmargin+anchorprobeloss. V129maskreplacesonlyt.protectwithverifiedactualV129actions; genericGTpositivehinge remains. Distillarm additionally5*mean_of_present_groups mean((risklogit-risklogit_teacher)^2): naturalactualcorrectteacheractions and probeGTpositiveedgeswhichteacheractuallyselectsinfreshonequeryglobalassignmentwithno-match. No negative/unknownteacheractionimitated. Frozenriskteacheroutputsdetached; sameV129warmstartallarms.',
  control='Trainall3arms60updates. V95_guardmustexactV132archivedmodelstateforall9folds. Modelchoicepermode/seedminmean3foldNATURALvalidationobjectiveOLD(noactionpreserve)+decisionmargin,identicalV132; no teacher/probevalidationloss, no heldvideo teacher replayforfitting. No metric-drivenweights/strengths/epochsafteroutcomes.',
  split='Wholeheld04/05/11excludedfromnatural/probe/sourceaux/temporaldataandteachercollection. Other9fullregisteredTRAINvideosonly. Upstreamhistoricalexposureandrepeatedfeedbackmeannew-headfoldsonly,notindependentwholepipelinevalidation.',
  evaluation='V129,copyinitV129,V95_guard,V129_mask,V129_distill onoriginal974realprefixframes,all3seeds. Noaugmentationatruntime. NativefullsequenceFN/FP/IDSW/IDF1/HOTA/Frag. Allrawboxes/scorespreservedandFNmeasured. Reportcorrectf62ID17->6andwrongf254ID54->29andalternative/lateraliasdecisionsasdiagnostic.',
  selection='V129mask/distillonlyeligible. One modepassesEVERYscene+combinedALL3seeds FN<=V129,IDSW<=V129,IDF1>=V129,strictprimarycombinedIDSWlower. ReportFN/IDF1-onlyguardandtargetcasesseparately. TiebreaklowerprimaryIDSW,largestworstIDF1delta,maskbeforestrongdistill. Else retainoriginalV95selectedreference; V129continuationreferenceunchanged; no failedfull-datarefit.',
  scope='NoDanceTrack0016/0020orotherprotected/comparisonimages/GT/inference/tuning. RegisteredMOT7andTRAIN0001/0002/0006only. Fixedhypothesis-drivenexperiment,repeateddevelopment; no frame-IDruntimeblocks or caseinjection.',
  input_hashes={str(data.OUT/f):sha(data.OUT/f) for f in ['examples.pkl','source_aux.pkl','temporal_rivals.pkl','tracking/train/metrics.csv']}|{str(parent.OUT/f):sha(parent.OUT/f) for f in ['probe_examples.pkl','probe_data_lock.json','training_complete.json','checkpoint_choice.json','tracking/train/metrics.csv']},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['long_gap_preservation_v131/train131.py','conflict_rivalry_relink_v129/train129.py','conflict_rivalry_relink_v129/model129.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_teacher_collection_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changed afterfreeze')
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p

"""Read-only label semantics and feature separability audit; no tracker update."""
from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'v129_teacher_protection_v133'));import common133 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
TASKS=['strict_long_vs_wrong_person','same_person_prior_long','physical_identity_long','strict_action_long']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();p={k:q[k] for k in ['inputs','GT','seeds','train_end','scenes','excluded']};p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),tasks=TASKS,
  objective='AuditV133natural/aux/probe/temporal/teacherlabelsemantics and current64rawinputinformation. NOtrackertraining,newruntimegate,thresholdchange,modelpromotionorprotecteddata. Diagnosticlinear/RBFclassifiersonly; neverusedintracking.',
  labels='RecomputeconservativeboxGTowners,newtargettwo-cropidentity,sourcehigh-twoanchoridentity,recentknownsourceconflicts,tail12conflicts,andlastnativeV82priorIDfromTRAIN-onlyCLEARmatches. Reproduceoriginalstock/extendedlabels exactly. PrimarynaturalcountsEXTENDEDviewonly635uniquequeries;eligibleedgesseparatefromstructural; stockpairedviewreportedseparately,notpooled. Same-personwrongprior meansknownsameanchorGT,norecentconflict,andoldrawID!=latestnativeprior,NOTprovenwrongpersonandNOTautomaticallysafere-link.',
  tasks_definition='Missinggap>fps and<=2fps. Task1strictcorrectlabel1vsanchorGTdifferenttarget(anyrecentconflictallowedinwrongperson). Task2strictcorrectvssame-personwrongprior. Task3physicalidentity:anchorGTsameandnorecentconflict(includingunknownprior/wrongprior)vsanchorGTdifferent. Task4strictcorrectvsoriginaleligiblelabel0incldifferentperson/conflict/wrongprior. Unknownidentitynevernegative. ProbeGTselectedsupervisionseparate; sourceauxclean/conflictlabelsnotconfusedwithactionlabels.',
  diagnostic='LeaveONEENTIREregisteredTRAINvideoout,all10videos. Fourtasks x38contextsubset/64context/effective82preencoderinputs xfixedlogistic/RBF-SVM. Effective82=clipped64CMcontext+clipped18SMsourceinputbeforelearned8encoder; rawsource18alreadycontainedinraw64,nocurrentnewobservations. LogisticC1lbfgsmax_iter2000;RBFC1gamma_scale;nofittingtracker/nohyperparametersweep. CMfitother9ALLnaturaleligibleinputs;SMfitother9eligible18plusother9sourceauxexactV129recipe,std>=.05,clamp8. Fitweightsquery-balancedwithineachclassthenclassbalanced,meanweight1. Min5rows/classand2videos/classoverall;foldmissingtrainingclassunavailable,notfakepredicted. Allheldrowsreportedwithcoverage.',
  metrics='Pooledunique-edgeOOFROC-AUC/AP/prevalenceandwithin-querytop1onlabelledmixedqueries. Correlatedquery/GTedgesarenotindependentsamples. Foreffective82linearonly500whole-video-clusterbootstrapsfixedseed134;conditionalonfrozenOOFscores,notretraineduncertainty/independenttest. NoIDF1/HOTAchunkaveraging,no significanceclaim.',
  augmentation_transfer='Separatefixedeffective82linear/RBFtrainonOTHER9V132selectedprobeedgesgap>1s,physicalsamevsdifferentanchors,naturalheldphysicalidentitytest. Real/syntheticdataneverpooledasindependentepisodes. UseSAMEother9naturalnormalization. No heldcase/scene/modelscoretuning.',
  descriptive='Featurequantiles/univariateAUC,nearest-other-videoexamples,exactoppositelabel64/38/26inputcollisionsandanchor-referencecrosscohortoverlap. Actualf62/f254onlydescriptive,notfit/select. FrozenV129/V133scoresonlyoriginal3heldTRAINprefixes,perseedseparately,notpooledasindependent. Separabilitysuccessnottrackingimprovement;failureofthesefixedprobesnotproofinformation-theoreticimpossibility.',
  scope='OnlyregisteredMOT7andDanceTRAIN0001/0002/0006,GT/cachesexisting. No0016/0020orotherprotected/comparisonimages/GT/inference/tuning. Repeateddevelopmentaudit,newdiagnosticvideoholdoutwithinTRAINpool,NOTindependentwholepipelinevalidation.',
  input_hashes={str(data.OUT/f):sha(data.OUT/f) for f in ['examples.pkl','source_aux.pkl','temporal_rivals.pkl']}|{str(parent.parent.OUT/'probe_examples.pkl'):sha(parent.parent.OUT/'probe_examples.pkl')}|{str(parent.OUT/f):sha(parent.OUT/f) for f in ['candidate_scores.csv','selection.json','training_complete.json']},source_models=q['warmstarts']+q['models'],source_plan_sha256=sha(parent.OUT/'plan.json'),codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_GT_reaudit_and_diagnostic_fitting=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changedafterfreeze')
 return p

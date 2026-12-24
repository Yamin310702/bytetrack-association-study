from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'separate_identity_continuity_v135'));import common135 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
REFS={'V129':'V129','V133_guard':'V133_guard','V133_mask':'V133_mask','V133_distill':'V133_distill','V135_control':'continuity_only','V135_split':'split_targets'}
MODES=['frozen_person','continuity_refit','margin_protected']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','warmstarts']}
 files=[parent.OUT/f for f in ['natural_examples.pkl','augmented_examples.pkl','training_complete.json','tracking/train/metrics.csv','selection.json']]+[data.OUT/f for f in ['source_aux.pkl','temporal_rivals.pkl']]
 files+=sorted((parent.parent.OUT/'teacher_targets').glob('*.json'))
 files+=[data.OUT/'features'/f'{r["scene"]}.pkl.gz' for r in p['inputs']]
 for seq in p['scenes']:
  for seed in p['seeds']:
   for method in REFS.values():files.append(parent.OUT/'tracking/train/MOT17/trackers'/f'{method}_s{seed}'/'data'/f'{seq}.txt')
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=MODES,references=REFS,optimizer=dict(updates_per_stage=60,lr=.001,weight_decay=.0001,clip=5),margin_weight=1.,teacher_weight=5.,
  steps='1:freezeallV1292226continuityweightsandnorms;trainONLY1057personweights60updateswithsameV135classbalancedidentityBCEmean(natural,probe). 2:replayfrozen_personvsno-headV129andallV133/V135refs;lockpredictionsbeforenativemetrics. 3:onlyafterStep2evaluation,loadsamefrozen_personcheckpointandfreezeitsidentityhead;unfreeze2226continuityweights60updatesintwoarms:matchedcontinuity_refitandmargin_protected. ProtocolfixedbeforeStep1,nostep2resultusedtotuneStep3.',
  architecture='ExactV135Separatedarchitecture and fixedfusion z_action=z_continuity-tanh(z_person).detach();fixedpenalty4sigmoid,base/no_match/bias/Decoder/rawtrajectories/YOLO/OSNet unchanged. Step1V129continuitystateexactatallupdates. Step3personstateexactfromStep1. ZeroidentityinitializationmustexactV129scores. No extra inputs/runtimeGT/frame-IDspecialrules.',
  identity_labels='ReuseV135derivedidentitylabels/read-onlyoriginalcontinuitylabels. Knowncleananchoredsamepersonincl16wrong-priorcasesidentity1;mixed/unknownmasked. Natural635queriesand916selectedprobequeriesarepaired/recycleddevelopmentdata,notindependentepisodes. Trainother9videosonlyeachfold.',
  continuity_loss='SameV135naturalobjective+V130decision_loss+5teacherfusedlogitMSEonverifiedactualcorrectV129TRAINactions. Bothstage3armsstartsameStep1stateanduseidenticaldata/optimizer. margin_protectedadds1*mean ReLU(A_V129-A_new) ONLYallowedstrictGTpriorlabel1withA_V129>0. A=base-no_match-bias-4sigmoid(z). Targetdetached. Allpositiveverifiedprioredgeswithpositiveteacherscore,notframe-IDexceptions; unknown/label0neverprotected. Personheadfrozen;nomarginoverrideatruntime. Thisissoftloss,notguaranteedconstraint.',
  checkpoint='FIXEDfinalupdate60eachstage/allseeds/folds;noearly-stoppingselection,coefficientsweep,validationmetricselectionorextrabudgetafteroutcomes. Training/heldlossloggingdiagnosticonly. BothStep3armsrunregardlessofStep2scoresunlessintegrityfails.',
  folds='Seeds20261201/02/03;registeredprimaryseed20261203. Heldwhole04/05/11excludedfromfit/probes/sourceaux/temporals/teacheractions. Fitother9fullregisteredTRAINvideos. Repeateddevelopment/newheadfoldsonly;notindependentwholepipelinevalidation.',
  comparison='Original974TRAINprefixframes04=367,05=292,11=315. Stage2:V129+all3V133+bothV135+frozen_person. Final:addcontinuity_refit+margin_protected. Copyfrozenreferencesbyteexact;copyinitV129freshreplayarraysmustexact;nativefullprefixFN/FP/IDSW/IDF1/HOTA/Frag/IDTP per sceneandcombinedall3seeds. Preserveboxes/scoresandmeasureFN.',
  success='EachnewarmpassesonlyifEVERYscene+combinedALL3seedsFN<=ref,IDSW<=ref,IDF1>=ref(tol1e-9)againstEACHV129,V133_distill,V135_splitANDprimaryseedcombinedIDSWstrictlylowereach. Reportall6refpairwiseandnewarmcomparisonsalso;averagesnotselection. SelectpassingarmbylowestprimaryIDSW,largestworstIDF1delta,frozen_personbeforemargin_protectedbeforecontinuity_refit. Ifnone,retainoriginalreferenceanddonotrefit/deploy. Reportmarginversusmatchedcontrolseparately.',
  scope='TRAINonlyMOT7andDance0001/0002/0006. NO0016/0020orotherprotected/comparisonvideos/GT/inference/tuning. No use of heldframe62 labels for fitting. No post-outcome threshold/loss/epochchange.',
  input_hashes={str(f):sha(f) for f in files},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['separate_identity_continuity_v135/model135.py','separate_identity_continuity_v135/train135.py','conflict_rivalry_relink_v129/train129.py','decision_margin_relink_v130/train130.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_step1_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changedafterfreeze')
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p


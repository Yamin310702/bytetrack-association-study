from pathlib import Path
import sys,json,datetime,gzip,pickle
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'decision_margin_relink_v130'));import common130 as control
data=control.prior;save=data.save;sha=data.sha;write=data.write
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=control.verify();p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','original_V95_models','warmstarts']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),collection=dict(target_stride=10,gap_seconds=[1.,1.5,2.],prelabel_cap_per_scene_per_gap=128,positive_cap_per_scene_per_gap=32,positive_cap_per_GT_per_gap=4,negative_candidates_per_probe=2),optimizer=dict(epochs=60,lr=.001,weight_decay=.0001,clip=5),
  objective='Add training-only clean long-gap recovery probes to V130decision-margin continuation. StartoriginalV129,notfailedV130. Same2226parameterarchitecture/norms/strength1,oldloss+decisionmargin plusoneprobeauxiliaryobjective. MatchedV130no-probecontrolisarchivedandmustreproduceexactlybeforetraining.',
  probes='Counterfactual observation-dropout augmentation,NOTnewnaturalocclusionepisodes. Twoactualconsecutivehighscoredetectionsfromsamecurrentrawtrack; source snapshots endatf-gap-1,freezehist/gallery/KFthenpredictwithoutinterveningupdates. ShadownewIDatf-1; allconfirmedobservedsnapshotIDsformcandidatepool,withallshadow sourcesinactive. FeatureformulaexactexistingStream/Context. Target/sourceGTonlyafterfeaturelock. GTuniqueonbothcurrentcrops;positiveonlyifalllast12and2highsourceownersknownsameascurrentGT. Differentperson/knownmixedsourcearenegatives; unknownmasked. Selectonecleanpositive+top2knownnegativesbyappearance,othercandidatefeaturesretainedbutlabelsunknown. Cap32pergap/sceneand4perGT/gapdeterministichash. Theseareauxiliaryphysicalidentity-preservationlabels,notclaimsaboutactualnative-priorIDactions.',
  training='Other9fullTRAINvideosonly; wholeheldvideoexcludedfromnatural/probe/sourceaux/temporalfit. KeeporiginalV129normbuffersunchanged,norefitonprobes. ProbesNOTusedinvalidation/checkpointselection. Fixed60extraAdamWupdateslr.001. PrimarynewmodelusesoldV129objective+V130decisionloss+probeBCE+probedecisionloss+0.5withinproberanking. Balancepositive/negativeclasses; unknownnotnegative.',
  checkpoint='Minimummean3foldNATURALheldprefixV130commonvalidationobjectiveonly,perseed. Samecheckpointcriterionasarchivedno-probecontrol. Noheldprobe-fitting,case-specificweights,extraepochs,strengthsorframe-IDrulesafteroutcomes.',
  comparison='OriginalV129,exactcopiedV129,archivedV130decision-marginno-probecontrol,andnewprobe-trainedmodel,all3seedsoriginal3MOTprefix974frames. Noaugmentationatruntime; originalcausalrealfeatures/rawtracker. Nativewhole-sequenceFN/FP/IDSW/IDF1/HOTA/Frag. Reportf62correct17->6andf254wrong54->29asdiagnostics; nohardcodedruntimeactions.',
  selection='Onlyprobe_trainedeligible: EVERYscene+combinedALL3seeds FN<=V129,IDSW<=V129,IDF1>=V129;strictprimarycombinedIDSWlower. Targetcaseoutcomesreportedwithoutcheckpointselectiononthem. If fail no promotion; originalV95remainsselectedreference. V129iscontinuationreferenceonly.',
  scope='OnlyregisteredMOT7/DanceTRAIN0001/0002/0006. No0016/0020orotherprotected/comparisonimages/GT/inference/tuning. NewheadwholevideoOOFonly,repeateddevelopmentguidedbypriorfeedback,NOTindependentvalidation. Dropoutprobesmaynotsimulaterealocclusionappearancecorruption.',
  input_hashes={str(data.OUT/f):sha(data.OUT/f) for f in ['examples.pkl','source_aux.pkl','temporal_rivals.pkl','tracking/train/metrics.csv','data_lock.json']},control_hashes={str(control.OUT/f):sha(control.OUT/f) for f in ['training_complete.json','tracking/train/metrics.csv','checkpoint_choice.json']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_collection_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'code changed after freeze')
 return p
def probes(seq):
 with gzip.open(OUT/'probe_features'/f'{seq}.pkl.gz','rb') as h:
  while True:
   try:yield pickle.load(h)
   except EOFError:return

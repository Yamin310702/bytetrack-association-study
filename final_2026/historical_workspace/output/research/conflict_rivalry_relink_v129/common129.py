"""Source-history/rivalry safety branch, frozen V127 re-link teacher."""
from pathlib import Path
import sys,json,datetime,gzip,pickle
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'long_gap_finetune_v127'));import common127 as parent
save=parent.save;sha=parent.sha;write=parent.write
SOURCE_NAMES=['history_count_log','high_fraction','score_mean','score_min','score_last','consecutive_cos_min','consecutive_cos_mean','last_EMA_cos','last_first_cos','recentmean_EMA_cos','pairwise_cos_mean','pairwise_cos_min','jump_max','jump_mean','gap_2seconds','high_age_2seconds','overlap_max','overlap_mean']
RIVAL_NAMES=['other_source_maxcos','other_source_margin','other_query_maxcos','other_query_margin','other_query_count_log','other_detection_maxcos','other_detection_margin','other_detection_count_log']
STRENGTHS={'safe025':.25,'safe050':.5,'safe100':1.}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();inputs=[parent.OUT/'examples.pkl',parent.OUT/'data_lock.json',parent.OUT/'tracking/train/metrics.csv',parent.OUT/'checkpoint_rules.json'];models=[]
 for seed in q['seeds']:
  for seq in q['scenes']:
   f=parent.OUT/'models'/f's{seed}'/seq/'e030.pt';models.append(dict(seed=seed,scene=seq,path=str(f),sha256=sha(f)))
 for x in q['inputs']:inputs.append(parent.OUT/'replay'/f'{x["scene"]}.pkl.gz')
 p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','training_frames','selection_frames']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=models,original_V95_models=q['models'],strengths=STRENGTHS,source_names=SOURCE_NAMES,rivalry_names=RIVAL_NAMES,
  collection='All10registeredTRAINvideos8424frames; reusefrozenrawobservations. Causal last12source observations, originalEMA/highgallery, current-detection/queryrivalry; nofuture input. Natural635queriesstock/extendedpairedviews. Additional confirmed-source snapshots every5frames, missinggap<=2fps. GT afterfeaturelock: sourceconflict=atleast2differentknownowners; clean=alllast12ownersknownsameand>=2; othersunknown. Auxiliarybalanced deterministicpervideoreservoir<=128clean+128conflicting; nooversamplingduplicates. Candidateactionlabels stayoriginalV127; unknownnotnegative. Temporalrivalryranking pairs useknownunsafeearlieredge andverifiedcorrectlateredge sameoldIDwithin2s; traininglabels mayreferencefuturetrainingevents,but each input remainspast/currentonly.',
  architecture='Frozen V127E30MLP (original validation-losswinner) with2s archive + source18->16ReLU->8ReLU encoder, sourceconflict8->1auxhead, candidate risk [pair26,query12,source18,rival8,sourceembedding8]=72->24ReLU->1. 2226newparameters. Score=V127candidate-4*strength*sigmoid(risk); no_matchunchanged. Downward-onlycorrectionpreservesnegativepairadvantagesbeforeglobalassignment,butlateraliasescanchange. NoGTconflictflagorfuturequeryinput. Zero-strengthcontrolmustexactV127.',
  optimizer=dict(epochs=30,lr=.001,weight_decay=.0001,clip=5,aux_cap_per_class_per_scene=128),
  loss='BalancedknowncandidateunsafeBCE(hardnegativeweight3)+0.5balancedsourceconflictBCE+0.5queryCE(adjustedscoreswithfixedbias)+0.5verifiedV95correctactionmargin0.25protection+0.5samequerypositive/negativeandtemporalrivalrankingmargin0.25+0.02safe-positivepenaltyL2. Trainingstrength1. ValidationobjectiveexcludesV95actionprotection; no metric-drivenlosschanges.',
  normalization='Newbranch64inputand18sourcefeaturemeans/std fitOTHER9TRAINvideosonly,std>=.05,clamp8. ExistingV127normalizers frozen. Newgapfeaturebounded0..1over2seconds avoids relyingonlyonsaturatedoriginalgapinput; nolabels infeatures.',
  folds='Whole-videoheldout04/05/11; fitother9fullregisteredTRAINvideos; entireheldvideoexcludedfromnormalizers,sourceauxexamples,temporalrivals andteacherprotection fit. Assessoriginal974prefixframesonly. Threepairedwarmstartseeds. Minimummean3foldvalidationobjectiveepochperseed; fixed30epochsbudget; noextraepochs/checkpointsafteroutcomes.',
  comparison='OriginalV95stock1s,retention2s,V127E30,zero-strengthV127control,and3predeclaredstrengths,all3seeds. IndependentonlineIDaliasdecoders onfixedcausalrawtrajectory; nativewhole-sequencemetricsFN/FP/IDSW/IDF1/HOTA/Frag. Allboxes/scorespreservedandFNmeasured. NoV128frame-specificblocks orGT-basedruntimepolicy.',
  selection='PromoteonlyifONEstrengthpassesEVERYscene+combinedALL3seeds FN<=,IDSW<=,IDF1>=againstBOTHsame-seedV95andfrozenV127E30,strictprimarycombinedIDSWlowerthanBOTH. ReportV95-onlypassseparatelyasdiagnostic,nopromotion. TiebreaklowerprimaryIDSW,largestworstIDF1deltaagainstboth,smallerstrength. ElseoriginalV95retained; nofull-data deploymentrefit.',
  scope='RepeatedTRAINdevelopment/newbranchOOFonly,notindependentwholepipelinevalidation. ArchitecturemotivatedbyScene05audit,soheldscenesarenotpristineindependenttest. No0016/0020orotherprotected/comparisonvideosimages/GT/inference/tuning. OnlyexistingTRAIN0001/0002/0006DanceTrackcanbemined.',
  input_hashes={str(f):sha(f) for f in inputs},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_collection_and_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changed after freeze')
 return p
def records(seq):
 with gzip.open(OUT/'features'/f'{seq}.pkl.gz','rb') as h:
  while True:
   try:yield pickle.load(h)
   except EOFError:return

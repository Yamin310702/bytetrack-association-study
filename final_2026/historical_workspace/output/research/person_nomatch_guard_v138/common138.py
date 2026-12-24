from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'frozen_continuity_margin_v137'));import common137 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
MODES=['V129','V137_frozen','no_match_guard']
DIAGNOSTICS=['diag_skip283','diag_skip28661','diag_skip_both']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();t=json.loads((parent.OUT/'step1_training_complete.json').read_text());p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','warmstarts']}
 files=[parent.OUT/f for f in ['candidate_scores.csv','changed_actions.csv','tracking/final/metrics.csv','tracking/final/CLEAR_matches.csv','step1_training_complete.json']]+[parent.parent.OUT/'natural_examples.pkl']
 files+=[data.OUT/'features'/f'{r["scene"]}.pkl.gz' for r in p['inputs']]
 for seq in p['scenes']:
  for seed in p['seeds']:
   for mode in ['V129','frozen_person']:files.append(parent.OUT/'tracking/final/MOT17/trackers'/f'{mode}_s{seed}'/'data'/f'{seq}.txt')
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=MODES,diagnostics=DIAGNOSTICS,seed2=p['seeds'][1],trained_models=[dict(path=r['model'],sha256=r['sha256'],seed=r['seed'],scene=r['held_scene']) for r in t['checks']],
  objective='ExplainV137frozen-personextraScene05seed2switchandtestONEGT-freeguardpreservingf62correctrelink. NOtraining,labelchange,thresholdsweep,checkpointorparameterupdates.',
  fixed_guard='Compute V129 raw adjusted candidate score using SAME frozenV129continuityinsideV137 and unchangedbase/no_match/bias. If A_V129<=0, cap fused score to min(fused_score,V129_score); otherwise leave fused score unchanged. Hence baseline-rejectedpaircannotbecome positive solelyfrompersonsupport. Existingzeroisdecoder/no-matchboundary,notnewtunedthreshold. Causalcurrent/pastinputsonly,allqueries/scenes/seeds,noGT/frame/IDexceptions. Personmaystillre-rank/boostbaselinepositivecandidates. GuarddoesNOTguaranteeallaliases/globalassignmentsmatchbaseline.',
  diagnostic_interventions='Seed2Scene05ONLY, fixed3counterfactualreplays: remove f283new64->old57; remove f286new67->old61; removeboth. Implementnegative-rewardmaskinqueryadapter,allothermodels/data/settingsunchanged. Other2scenesprefixes copiedfrozen seed2. Reference/GTmotivatedcase-specificinterventionsareOFFLINECAUSALDIAGNOSTICSONLY,neverruntimeguardorretrainedlabels.',
  replay='Original974TRAINprefixframes04=367,05=292,11=315. FactualV129+V137fresharraysmustexactall9scene/seedarchives. CompareGT-freeno_match_guardall3seeds/all3prefixes,plus3diagnosticsseed2. Captureprealiasstate,candidatepoolallowed,guardscores,assignments,collisionlogs,frame283/286andf62. Lockallpredictionsbeforemetrics.',
  labels='Retainunknownpairlabelsatf283/f286. NativeCLEARGTmatchesandIDSWlocateoutputtrajectoryerror;theyarenotautomaticallyconservativeunique-croptraininglabels. Neverflipunknownsupervisionfrommetricoutcome.',
  evaluation='NativecompleteprefixFN/FP/IDSW/IDF1/HOTA/Frag/IDTP,per-sceneandcombined;notframechunkaverages. Copyinitreferencearraysandmetricrowsexact. Countlostnewrelinkopportunitiesandstatecoverage/limits. No independentvalidationclaim: rulemotivatedbyTRAINScene05inspection.',
  success='GuardpassesthistaskonlyifEVERYscene+combinedALL3seedsFN<=,IDSW<=,IDF1>=bothV129andV137frozen(tol1e-9),strictseed2combinedIDSWlowerthanV137frozen,andactualf62new17->old6acceptedALL3seeds. ReportequalitytoV129notnewSOTA/newlearningorindependentimprovement. No selectionofthediagnosticframeblocks. Ifguardfails,reportfailureandretainoldreference.',
  scope='RegisteredTRAINMOT7andDance0001/0002/0006;replayONLYoriginalTRAIN04/05/11prefixes. NoDance0016/0020orotherprotected/comparisonaccess/tuning. Nomodelrefit,additionaldata/NNarchitecture/hyperparametersweepordeploymentoverwrite.',
  input_hashes={str(f):sha(f) for f in files},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['frozen_continuity_margin_v137/model137.py','separate_identity_continuity_v135/model135.py','conflict_rivalry_relink_v129/model129.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_diagnostic_guard_replay=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p


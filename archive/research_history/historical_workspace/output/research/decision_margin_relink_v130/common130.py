from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'conflict_rivalry_relink_v129'));import common129 as prior
save=prior.save;sha=prior.sha;write=prior.write
MODES=['continue_old','decision_margin']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=prior.verify();p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','original_V95_models']};warm=[]
 for seed in p['seeds']:
  for seq in p['scenes']:
   f=prior.OUT/'models'/f's{seed}'/f'{seq}.pt';warm.append(dict(seed=seed,scene=seq,path=str(f),sha256=sha(f)))
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),warmstarts=warm,modes=MODES,optimizer=dict(epochs=60,lr=.001,weight_decay=.0001,clip=5),strength=1.,margin=.25,
  objective='Controlled continuation of V129 safety head: oldloss60additionalupdates versus oldloss+decisionmargin60updates. Same2226parameterarchitecture,allfeatures,normbuffers,rawtracker,2sarchive,baseV127MLP,no_match,bias,EMA,frozenYOLO/OSNet. No source-logit wiring or capacity/strength changes.',
  decision_loss='D=0.5mean_active_known_unsafe ReLU(a_new+.25) +0.5mean_known_safe_with_base_a>0 ReLU(min(.25,.5*base_a)-a_new). Unsafeactiveiffa_new>-.25; weights1+2*hardnegative. Known=eligibleandGTlabel>=0. Unknownmasked,notnegative. NoGT-basedruntimegate. Unsafehingeeveninpartiallylabelledqueries; correct-basepositivehalf-marginpreventsblanketallreject. OriginalV95actionprotectionretained.',
  training='WarmstartsameV129OOFcheckpoint for bothmodes. FreshAdamWsameLR/budget/order; originalV129newbranchnormalizersfrozen. Fitexactother9fullTRAINvideos,excludeentireheldvideo inclnormalization/auxiliary/temporalrivals. Sameoldsourceconflict/rivalrydata; no newScene05caseweights or syntheticlabels.',
  checkpoint='Per mode and seed choose min mean3heldprefix validation objective OLD(no V95actionpreserve)+D, common to both modes. Fixed60update continuation; evaluate only chosencheckpoint. No metric-drivenepoch/strengththresholdchanges. V129initial30stepcheckpoint remains reference.',
  compare='V95,V127,V129,copyinitV129,continue_old,decision_margin;all3seeds,3scenes original974prefixframes. Closedlooppublic-IDdecoding onfrozencausalfeatures. Native whole-sequenceFN/FP/IDSW/IDF1/HOTA/Frag; controlsarraysandmetricsmustexactarchives. Reportactualtarget254action,alternativeIDs andlateraliases asdiagnostic,neverinjectedblocks.',
  selection='Onlydecision_marginselectable; mustpassEVERYscene+combinedALL3seeds FN<=,IDSW<=,IDF1>=againstBOTHV95andV129,strictprimarycombinedIDSWlowerthanBOTH. Also reportV127andcontinue_oldwithoutpromotion. If fails retainV95; nooutcome-drivenreruns/full-datarefit.',
  scope='Training-only registeredMOT7+Dance0001/0002/0006,heldnewheadfolds04/05/11. This is repeateddevelopment inspiredbyScene05diagnosis,notindependenttest/whole-pipelineOOF. No0016/0020orotherprotected/comparisonimages/GT/inference/tuning. No frame-specificruntimecode.',
  diagnosis_sha256=sha(OUT/'V129_loss_path_audit.json'),input_hashes={str(prior.OUT/f):sha(prior.OUT/f) for f in ['examples.pkl','source_aux.pkl','temporal_rivals.pkl','data_lock.json','selection.json','tracking/train/metrics.csv']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'code changed after freeze')
 return p

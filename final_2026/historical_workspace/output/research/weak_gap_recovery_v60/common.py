from pathlib import Path
import sys,json,importlib.util
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V58=ROOT/'yolo_unfreeze_v58';V59=ROOT/'yolo_epochs_v59'
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
base=module('v60_base_common',V58/'common.py')
for name in ['SHARED','IDDATA','WARM','ENCODER']:globals()[name]=getattr(base,name)
sys.path.insert(0,str(HERE));sha,save,write=base.sha,base.save,base.write
def prepare():
 old=base.prepare();models=[];inputs=[]
 for seed in old['seeds']:
  path=V59/'results/models/e04'/f's{seed}'/'final.pt';s=json.loads(path.with_name('summary.json').read_text());assert sha(path)==s['sha256'];models.append(dict(seed=seed,path=str(path),sha256=sha(path)))
  for e in old['evaluation_inputs']:
   method=f'e04_s{seed}';cp=V59/'results/cache'/method/f'{e["sequence"]}.npz';pred=V59/'results/tracking/validation_development_half/MOT17/trackers'/method/'data'/f'{e["sequence"]}.txt';meta=json.loads(pred.with_suffix('.json').read_text());assert sha(cp)==meta['cache_sha256'] and sha(pred)==meta['prediction_sha256'];inputs.append(dict(seed=seed,sequence=e['sequence'],info=e['info'],GT=e['GT'],GT_sha256=e['GT_sha256'],cache=str(cp),cache_sha256=sha(cp),reference_prediction=str(pred),reference_sha256=sha(pred)))
 plan=dict(task='Fixed epoch4 YOLO with added score0.08–0.10 one-missed-frame recovery; no retraining',date='2026-12-12',seeds=old['seeds'],arms=['control','raw_gap1','safe_gap1','safe_continuation'],detector_models=models,rank_models=old['models'],inputs=inputs,detector_floor=.08,baseline_floor=.10,baseline_max_low_gap=4,extra_weak_gap=1,weak_IoU_min=.5,safe_EMA_cosine=.8,safe_last_high_cosine=.8,safe_reward_margin=.2,protocol='Preserve original high/low/recovery/confirmation/birth logic. Additionalweakstageafteralloriginalassociationsbeforebirth/lost-state marking; onlyunmatchedconfirmedtracks with exactly1missedframe;onlyweak0.08<=score<.10detections;no weakbirth/tentativeconfirmation/galleryupdates. Normal>=.10K4scopeunchanged. safe_continuation alsoallowsgap0ONLYafterpreviousacceptedweakrecovery;normalmatchclearscontinuationprivilege. Same safetychecks everyweakframe.',controls='SamefrozenE4YOLO/OSNet/V31/KF/assignment/lifecycle. Regenerate.08NMS;requireALL>=.10boxesnumericexactarchivedperframe;strongfeaturesreusedexact,rowaligned;encodeweakcropfresh. OffmodewithaugmentedinputmustmatchoriginaltrackerandarchivedE4outputsforfull6seed-sequences.',weak_score='Raw uses frozenV31reward=log(EMAcos/.8)+pairMLP−noMatchMLP,originalIoU.5,validgallery+embedding;Hungarianwithunmatcheddummies. Safe additionallyEMAcos>=.8,lasthighcos>=.8,androwANDcolumnrewardmargins>=.2againstALLgeometricallyallowedmodel-validweakrivalsandno-match0. Thresholdsfixedbeforemetrics;noGTdecisioninputs.',primary_acceptance='MeanFNstrictlylowerandFNnotworseineachseed;IDSWnotincreasedineachseed;IDF1andHOTAnotdecreasedineachseed(tolerance1e-9numericalonly). Reportper-sequenceIDSWseparately;additionalstrictsequencestabilityflag. SelectamongpassingarmslowestmeanFN,thenhighestHOTA/IDF1,fewerFP,safeonexacttie. No retuningifnonepasses.',scope='AlreadyinspectedMOT09/13windows636frames;all3seeds;developmentonly,noindependentconfirmation. Weakdet-scorefeaturesbelowoldtrainingfloorconstituteasmallinputshift. Localmotion/appearance/marginsarenotidentityproof. GToperationalownerlabelsdiagnosticonlyafterreplay.',source_tracker=dict(path=str(ROOT/'selective_gap_gate_v48/tracker.py'),sha256=sha(ROOT/'selective_gap_gate_v48/tracker.py')),source_files={str(V58/f):sha(V58/f) for f in ['net.py','infer.py','common.py']},code={str(HERE/f):sha(HERE/f) for f in ['common.py','net.py','generate_tracker.py','recovery_tracker.py','weak_rules.py','extract.py','replay.py','evaluate.py','test_recovery.py']})
 f=OUT/'plan.json'
 if f.exists():assert json.loads(f.read_text())==plan,'V60 locked plan changed'
 else:save(f,plan)
 for r in plan['rank_models']:assert sha(r['path'])==r['sha256']
 for r in inputs:assert sha(r['GT'])==r['GT_sha256']
 return plan

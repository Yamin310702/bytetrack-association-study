from pathlib import Path
import sys,json,hashlib,csv,importlib.util
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V58=ROOT/'yolo_unfreeze_v58'
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
base=module('v59_original_common',V58/'common.py')
for name in ['SHARED','IDDATA','WARM','ENCODER']:globals()[name]=getattr(base,name)
sys.path.insert(0,str(HERE))
sha,save,write=base.sha,base.save,base.write
def prepare():
 old=base.prepare();plan=dict(task='Fixed detection-only YOLO epoch1/2/4/8 study with exact epoch2 replay and preserved AdamW state',date='2026-12-12',seeds=old['seeds'],arms=['frozen','e01','e02','e04','e08'],epochs=[1,2,4,8],max_epochs=8,det_lr=old['det_lr'],identity_lr=old['identity_lr'],weight_decay=old['weight_decay'],records=old['records'],totals=old['totals'],models=old['models'],evaluation_inputs=old['evaluation_inputs'],trainable_YOLO_layers=old['trainable_YOLO_layers'],warm=old['warm'],initialization='Restart same V58det_only initialization perseed because V58 did not save AdamW state. Same data/order/loss/LR; requireALL modelstate tensors at epoch2 equal archivedV58 before proceedingpast2. Preserveoptimizerstate at1/2/4/8 forfuture continuation.',loss=old['loss'],training='Only det_only arm:identity descriptors detached, identity auxiliaryheadtrainablebutidentitygradientdoesnotupdateYOLO. Same frozenBN/DFL/backbone and fixedOSNet/V31. Exactly99steps/epoch,8epochs792updatesperseed; no LR schedule, no augmentation or newdata.',inference='Same V58 640/floor.1/NMS.7/OSNet/V31K4. Reuse frozen and epoch2 archived predictions/caches onlyaftermodeltensorparity. FreshYOLOandOSNet at1/4/8. Never reuse updated-model detections across epochs.',development_selection='CompareALL four checkpoints on alreadyinspected09/13windows636frames. ONE global epochbymeanHOTA,thenmeanIDF1,thenfewerIDSW,thenearlier epoch. This is developmentselection,not independenttest. ReportFN/FP/Frag/Paretoandallseeds; noautomaticreplacement orclaimbestuniversalmodel.',validation='Same26pairvalidationloss reported everyepoch fordescriptivelearningcurves; fixed8epochbudget, no posthocLR/threshold/seed/epoch beyondpredeclared1/2/4/8.',scope='No newimages/identities; same99imagepairs325labels firsthalves04/05/11. RepeatedseenMOTwindows; matchedrecall thresholdcontrolnotdone; noindependentconfirmation. Moreepochs canchangecalibrationandFP/FN tradeoff.',source_plan_sha256=sha(V58/'results/plan.json'),source_files={str(V58/f):sha(V58/f) for f in ['common.py','net.py','train.py','infer.py','evaluate.py']},code={str(HERE/f):sha(HERE/f) for f in ['common.py','net.py','train.py','infer.py','evaluate.py']})
 f=OUT/'plan.json'
 if f.exists():assert json.loads(f.read_text())==plan,'V59 locked plan changed'
 else:save(f,plan)
 return plan

from pathlib import Path
import os,sys,json,hashlib,csv,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/v58_yolo');os.environ['YOLO_AUTOINSTALL']='false'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';SHARED=ROOT/'shared_yolov8_motion';IDDATA=SHARED/'identity_joint_v10/results';WARM=SHARED/'alpha_training_v17/results/models/a025_s20261201/final.pt';ENCODER=ROOT/'neural_recovery_reid'
for rel in ['modular_bytetrack/yolov8n_study/deps','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def prepare():
 inventory=json.loads((IDDATA/'data_inventory.json').read_text());reference=json.loads((ROOT/'research_solution_v56/results/plan.json').read_text());records=[dict(r,path=str(IDDATA/r['path'])) for r in inventory['records']];plan=dict(task='Matched partial YOLO unfreeze pilot with detection and auxiliary identity gradients; fixed downstream own V31 tracker',date='2026-12-12',seeds=[20261201,20261202,20261203],arms=['frozen','det_only','det_identity'],epochs=2,det_lr=.00001,identity_lr=.001,weight_decay=.0001,identity_weight=1.,trainable_YOLO_layers=[15,18,21,22],frozen='Backbone and other neck layers; all BatchNorm running statistics; DFL integral; downstream V31 and OSNet.',warm=dict(path=str(WARM),sha256=sha(WARM)),records=records,inventory_sha256=sha(IDDATA/'data_inventory.json'),totals=inventory['totals'],models=reference['models'],evaluation_inputs=[r for r in reference['inputs'] if r['phase']=='validation'],loss='Ldet/image + weightedBCE(identity); positive_weight230/95 from training only. Frozen:only auxiliary identity head updates. det_only:identity descriptors detached, so only Ldet changesYOLO. det_identity:identity gradients reach sharedP3/layer15 too. Same identicalhead/detectorinitialization and batchorders perseed acrossarms.',architecture='Original640inferenceYOLO checkpoint; train320real-imagepair forward; P3 bilinear3x3ROI→mean64D L2; symmetricabsdiff/product128→LayerNorm→MLP64ReLU16ReLU1. No currentGT boxes forward: observed detection boxes from archivedactualqueries. Newidentityheadauxiliaryonly,not substitutedforOSNet/V31atinference.',selection='Fixed final epoch2, no selection/sweep; report helddevelopment pairlosses0/1/2 without picking checkpoint. Allthree seeds. Not a search for best epoch.',tracking='Full09/13reused636frames at640,NMS.7,floor.1; freshOSNet pernewdetectionbox,unchangedownV31originalseed,K4originalIoUgates. FrozencontrolreusearchiveonlyafteractualYOLO/NMS/encoderparityprobe; otherwisefreshforward.',detection='IoU.5 maximum-cardinality matching on TrackEval-preprocessed valid/ignoredGT atfloor.1; reportTP/FP/FN,precision/recall; notAP.',scope='Small99train imagepairs/325identitypairs;26validationimagepairs/36identitypairs. ExistingseenMOT data; no newimages/people; noindependentconfirmation. UpdatingYOLO shifts downstreamfrozenranker distribution. MOTperson-onlylabelsnotcompleteCOCOlabels; noignore-regiontrainingmask.',code={str(HERE/f):sha(HERE/f) for f in ['common.py','net.py','train.py','infer.py','evaluate.py']},encoder={str(ENCODER/f):sha(ENCODER/f) for f in ['encoder.py','vendor/osnet.py','weights/osnet_x0_25_msmt17.pth']})
 f=OUT/'plan.json'
 if f.exists():assert json.loads(f.read_text())==plan,'Locked V58 plan changed'
 else:save(f,plan)
 for r in records:assert sha(r['path'])==r['sha256']
 for r in plan['models']:assert sha(r['path'])==r['sha256']
 for r in plan['evaluation_inputs']:
  for k in ['cache','features','GT']:assert sha(r[k])==r[k+'_sha256']
 return plan

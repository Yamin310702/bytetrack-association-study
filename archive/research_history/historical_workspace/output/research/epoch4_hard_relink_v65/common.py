from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/v65_yolo');os.environ['YOLO_AUTOINSTALL']='false'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V64=ROOT/'learned_relink_v64';V58=ROOT/'yolo_unfreeze_v58';SHARED=ROOT/'shared_yolov8_motion';WARM=SHARED/'alpha_training_v17/results/models/a025_s20261201/final.pt';ENCODER=ROOT/'neural_recovery_reid'
for rel in ['modular_bytetrack/yolov8n_study/deps','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','learned_relink_v64']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def lock_code(stage,files):
 v={f:sha(HERE/f) for f in files};p=OUT/'code_locks'/f'{stage}.json'
 if p.exists():assert json.loads(p.read_text())==v,'Stage code changed: '+stage
 else:save(p,v)
def prepare():
 old=json.loads((V64/'results/plan.json').read_text());detectors=[]
 for seed in old['seeds']:
  path=ROOT/'yolo_epochs_v59/results/models/e04'/f's{seed}'/'final.pt';m=json.loads(path.with_name('summary.json').read_text());assert sha(path)==m['sha256'];detectors.append(dict(seed=seed,path=str(path),sha256=m['sha256']))
 p=dict(task='Fresh E4 detections + retained-data and GT-verified hard-negative relink training',date='2026-12-13',seeds=old['seeds'],rank_models=old['rank_models'],detectors=detectors,full_inputs=old['selection_inputs'],train_boundaries={e['sequence']:e['info']['validation_frames'] for e in old['train_inputs']},inputs=old['inputs'],base_data=old['base_data'],base_selection=old['base_selection'],arms=['control','candidate_frozen','previous_v64','replay_head','e4_strict','e4_hard'],rule=old['rule'],
  inference='ExactlyV64deploymenteligibilityandnormaltracker;E4>=.1at640NMS.7max_det1000,OSNetrecomputedfornewboxes. Newheadonlyresidualrelinkstage;normalV31/E4/OSNetfrozen.',
  cache='Freshallframes04/05/11total2787perseed,3seedE4models. Prefixfirsthalvestraining1393, suffixlaterselection1394. Windowselectionhistoriesmaywarmupfromprefixbutnolabelsfromsuffixentertraining. BeforecacheverifyactualE409/13probesagainstarchivedboxesANDreid.',
  training=dict(epochs=10,lr=.0001,weight_decay=.0001,batch=128,extra_cap=2019,max_repeats=4),
  data='Keepall20192originalqueriesineachepoch. e4_strict=currentV64strictlast2+galleryownerlabels,originaldeploymentcandidates,30frameblockcap. e4_hard=ALL e4_strictplusGTverifiedhistorical-high-anchor/deploymentqueriesandbroaderOFFLINEcandidatecontexts. Galleryanchorrequirestwohighobservationsat/beforegalleryframesamecleanGTandgallerysameGT. Unknownsnevernegative. PresentmarkedGTrequired;no-matchonlyallcandidateownersknownandnoneanchor.',
  mining='Offlineonly: sameexistinglostsourcesandunusedboxes,XYmaha<=16,EMAandlasthighcos>=.5,size.5..2,duplicateoutputveto. Deploymentgateunchanged. Recompute18/9featuresunderminingmask;doNOT feedGTtodecisions. Keepwholequeryincludingallpositivesandunknownmasks; capper(scene,GT,kind,10frameblock),dedupfullfeatures/labelsacrossseed/base/strict. No jittered/syntheticGTboxes,no fabricatedbackgroundnegatives.',
  selection='CommonE4DEPLOYMENTcandidatequerieswithstrictorverifiedhistorical-highsourceanchor,onlylater04/05/11. No broadminingselection. Objective.5originalselectionmacroCE+.5E4deploymentmacroCE,includingepoch0. Samecommonselectionforallthreeheadtrainingarms. No09/13labelsfortraining/checkpointselection.',
  controls='replay_headextraoriginaldraws,e4_strictextraonlystrictE4,e4_hardextraallstrict+hardE4. Sharedextrabudget=min(2019,4*numberstrict),identicaloriginalorderandupdatecount. Fine-tuneseparate1330paramheadfromcorrespondingV31,notfrompreviousselectedV64. previous_v64checkpointreportedasreference,notmatcheddata-onlycontrol.',
  promotion='MeanFNstrictlylowerandeachseedFN/IDSWnotworsevsE4;fullqualityalsoeachseedIDF1/HOTAnotworse. Reportallarms/seeds,per-sceneIDSW. No thresholdretuneorbestseedafter09/13metrics. AllpreviouslyseenMOTdevelopment,notindependentconfirmation.',
  sources={str(V64/f):sha(V64/f) for f in ['eligibility.py','relink_tracker.py']},encoder={str(ENCODER/f):sha(ENCODER/f) for f in ['encoder.py','vendor/osnet.py','weights/osnet_x0_25_msmt17.pth']},bootstrap_code={f:sha(HERE/f) for f in ['common.py','net.py','infer.py']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked V65 plan changed'
 else:save(path,p)
 for path,h in p['sources'].items():assert sha(path)==h
 for path,h in p['encoder'].items():assert sha(path)==h
 for m in p['rank_models']+p['base_data']+p['base_selection']:assert sha(m['path'])==m['sha256']
 return p

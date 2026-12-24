from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def prepare():
 old=json.loads((ROOT/'v31_hard_training_v57/results/plan.json').read_text());selection=json.loads((ROOT/'retention_selection_v54/results/plan.json').read_text());epoch=json.loads((ROOT/'epoch4_fn_audit_v61/results/plan.json').read_text())
 p=dict(task='Residual candidate eligibility + backprop-trained lost-ID relink head, fixed E4 detections and normal V31',date='2026-12-13',seeds=old['seeds'],rank_models=old['models'],base_data=old['base_data'],base_selection=old['selection_data'],train_inputs=old['train_inputs'],selection_inputs=selection['selection_inputs'],inputs=epoch['inputs'],arms=['control','candidate_frozen','replay_head','learned_relink'],
  rule=dict(missing_min=1,missing_max=15,mahalanobis_xy_squared_max=9.21034,EMA_cosine_min=.70,last_high_cosine_min=.70,size_ratio_min=.5,size_ratio_max=2.,duplicate_output_IoU=.70),
  architecture='Own normal1330parameter V31 frozen; separate same1330parameter pair18→32ReLU16ReLU1 andquery9→16ReLU1 warmstarted fromcorrespondingV31. NewheadusedONLY residual lost-ID stage. YOLO E4 andOSNet frozen;noYOLOupdate.',
  eligibility='Afteroriginalconfirmedhigh/low/K4recovery/tentativehighconfirmation, beforebirths. Onlyunuseddetections>=.1 andunusedconfirmedtracks with1..15missingobservations,>=2historyobservations,validhighgallery. XYMahalanobiscovarianceH/P/Rplusappearance/sizegate; noIoUminimum. IgnorecandidateboxesIoU>=.7withalreadyemittedboxes. Originalstages unchanged; recoveredtracksaffectfuturecompetition.',
  scoring='Original18/9features recomputed undernewcandidate mask. Netrewardlog(EMAcos/.8)+paircorrection−nomatchscore. OwnHungarian+unmatcheddummies;requirepositive reward. ReuseoldID,currentobservationonly,nobackfill,nolowbirths. Relinkstage doesnotupdatehighgallery; subsequentnormalhighupdatesdo.',
  train_detector_caveat='Newrollouts useexistingtrain/selectiondetector+OSNetcache,NOTepoch4cache. EvalusesfixedE4cache. Detectorfeaturedistributionmismatchnotisolated;separateheadnotjointYOLOtraining.',
  training=dict(epochs=10,lr=.0001,weight_decay=.0001,batch=128,extra_repeats=4,extra_cap=2019),
  data='All20192originaltrainingquerieseach epoch. New residual-stagequeries fromfirsthalves04/05/11under3frozenseedrollouts;strictpastlast2owners+galleryowneragreement;GTafterupdateonly. Unknownmasked;no-matchonlyallcandidatesknownandanchorabsentfromcandidateowners whileGTpersonpresent. Dedupfullfeatures acrossseeds andbase;caponeper(scene,GT,positive/no-match,30frameblock). Existingoriginaltrainingcontextsretained,notrelabeled.',
  selection='Later04/05/11windows,reusedselection, temporalnotidentitydisjoint. Freezecheckpointsbefore09/13evaluation. Minimize0.5originalscene-macroCE+0.5newrelinkscene-macroCE,includingepoch0. Ifanynewselection sceneempty,excludeitembutreport;ifallnewselectionempty stop. No09/13GTusedfortraining/selection.',
  controls='candidate_frozen=neweligible stagewithfrozenV31;replay_head=extraequallybudgetedoriginaldraws;learned_relink=extrasnewrelinkqueries. Sameoriginalpermutations/updates;onlyextraquerysource differs. Allpredeclaredarms/seedsreported,notbestseeds.',
  promotion='FNmeanstrictlylowerandFN/IDSWnotworseineachseed;alsoIDF1/HOTAnotworseineachseed. Reportper-scenechecks. No retuneaftermetrics. Developmentcandidateonly,notindependenttest.',
  fixed_sources={str(ROOT/'selective_gap_gate_v48/tracker.py'):epoch['source_tracker_sha256'],str(ROOT/'shared_yolov8_motion/rollout_data_v31/network.py'):sha(ROOT/'shared_yolov8_motion/rollout_data_v31/network.py'),str(ROOT/'shared_yolov8_motion/rollout_data_v31/features.py'):sha(ROOT/'shared_yolov8_motion/rollout_data_v31/features.py')},
  code={f:sha(HERE/f) for f in ['common.py','eligibility.py','generate_tracker.py','relink_tracker.py','collect.py','train.py','replay.py','test_relink.py']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan changed'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 for m in p['rank_models']+p['base_data']+p['base_selection']:assert sha(m['path'])==m['sha256']
 for e in p['train_inputs']+p['selection_inputs']:
  for k in ['cache','features','GT']:assert sha(e[k])==e[k+'_sha256']
 for e in p['inputs']:
  for k,h in [('cache','cache_sha256'),('GT','GT_sha256'),('reference_prediction','reference_sha256')]:assert sha(e[k])==e[h]
 return p

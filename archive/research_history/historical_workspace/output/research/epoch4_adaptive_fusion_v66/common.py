from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V65=ROOT/'epoch4_hard_relink_v65'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','epoch4_hard_relink_v65']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def lock_code(stage,files):
 data={f:sha(HERE/f) for f in files};p=OUT/'code_locks'/f'{stage}.json'
 if p.exists():assert json.loads(p.read_text())==data,'Stage code changed: '+stage
 else:save(p,data)
def prepare():
 old=json.loads((V65/'results/plan.json').read_text());inv=json.loads((V65/'results/inventory.json').read_text());hard=[r for r in inv if r['phase']=='train'];caches=[]
 for e in old['full_inputs']:
  for seed in old['seeds']:
   path=V65/'results/cache'/f's{seed}'/f'{e["sequence"]}.npz';meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['cache_sha256'];caches.append(dict(seed=seed,sequence=e['sequence'],path=str(path),sha256=meta['cache_sha256'],detector_sha256=meta['model_sha256']))
 p=dict(task='ReviewV49, trainfixed/adaptive residual motion-appearance fusion and testselectivegating onE4',date='2026-12-13',seeds=old['seeds'],rank_models=old['rank_models'],detectors=old['detectors'],full_inputs=old['full_inputs'],train_boundaries=old['train_boundaries'],inputs=old['inputs'],base_data=old['base_data'],cached_E4=caches,hard_data=hard,
  arms=['control','selective_only','fixed_original_gate','adaptive_original_gate','fixed_selective','adaptive_selective'],
  gate='OriginalIoUedgesalwaysretained. Missinggap0..4:noextraedges. Missinggap5..15:originalIoU OR XYmaha<=9.21034 AND EMA+lasthighcos>=.70 AND size ratios.5..2. In selective mode low recovery poolgapextends4→15; highstageoriginalpool retained. No expansion aftergap15. OtherKF,birth,tentativeconfirmation,retention unchanged.',
  architecture='V49featuregroups,4heads596params:motion11→16ReLU1,app6→16ReLU1,gate8→8ReLU1,noMatch9→16ReLU1. Frozen1330V31anchor. delta=alpha*motionDelta+(1-alpha)*appDelta-noMatchDelta;finalcandidate=appearanceprior+V31pair+delta,noMatch=V31query. Zerooutputinit ensures EXACT baseline scores atstep0. Fixedalpha=.5 vslearnedsigmoid. Thisisresidualadaptation,notdirectV49absolute-logit replacement. AlphaweightsCORRECTIONS,notcalibratedreliabilityprobability.',
  feature_caveat='MotionheadgetsIoU,normalizedgeometry,gap,lastscore,highflag,KFsigmas. ExactXYMahalanobisusedbycandidategate,notanexplicit18Dheadfeature. AppearanceheadgetsEMA/lasthighcos,galleryage,margins,candidatecount. Gateinputconfidence/gap/galleryage/ambiguity/KFsigmas.',
  data='All20192originalqueriesretained;freshE4high/low/recoveryqueriesfrom3selective-V31frozenrollouts04/05/11. Prefixtrain,suffixselection. Strictrecent2+galleryorverifiedhistoricalhighanchor;GTonlyAFTERupdate. Unknownmasked,no-matchonlyallALLOWEDcandidatesknownandnoneanchor. Traincaponeper(scene,GT,stage,kind,10frameblock),dedupfullfeature/labelbytes. Append219V65E4strict+hardqueriesafterdedup;no09/13labeltraining.',
  training=dict(epochs=20,lr=.0003,weight_decay=.0001,batch=128,anchor_penalty=.01,hard_repeats=4,extra_fraction=.10),
  sampling='Each epoch ALLold+new+hardtrainingqueriesonce;appendmin(floor(.1N),4H)newE4knownnegativequerydraws. Sameorders/updatesforfixed/adaptive;H excludeslegacy-onlyqueries. UniformquerylistwiseCE + .01mean(delta²onknownpairs). AllbaseV31weightsandnormalizationbuffersfrozen;deltaheadscalerfittraininguniononly,std>=.05.',
  selection='Commonlater04/05/11E4selective-generatorqueries:objective=.5scene-macroCEall+.5scene-macroCEhard(no-matchormixed). Includeepoch0. Ifnohardselection stop;reportcoverage. Runall20epochs,selectcheckpointbyobjective,not09/13tracking. Sameidentitiescanstraddletemporalboundary;notindependent.',
  evaluation='Sixarms;fixed/adaptiveoriginal/selectiveuseSAMEselectedheadperseed,toggledeploymentgateonly. Gateon/offheadtrainingcontextshiftispartofdeploymentablation. Allseedsreported,nonebestpicked. SameE4evaluationboxes/features/nativefullsequenceevaluation. No policytuningaftermetrics.',
  acceptance='MeanFNstrictlylowerandperseedFN/IDSWnotworse;fullqualityalsoperseedIDF1/HOTAnotworse. Reportper-sceneIDSWandidentityrecoverylabels,notphysicalocclusionrate.',
  review=dict(path=str(ROOT/'adaptive_fusion_v49/results/means.csv'),sha256=sha(ROOT/'adaptive_fusion_v49/results/means.csv'),findings='OriginalV49combinedoriginalIDSW80HOTA43.154,adaptiveIDSW188HOTA39.127. Olddetector/data/directreplacement/validationselectiondiffer;notnumericE4baseline. Newcomparisonjointlychangesinit/data/selection;notisolatedcauseofoldfailure.'),
  sources={str(ROOT/f):sha(ROOT/f) for f in ['selective_gap_gate_v48/tracker.py','shared_yolov8_motion/rollout_data_v31/network.py','shared_yolov8_motion/rollout_data_v31/features.py','adaptive_fusion_v49/model.py','epoch4_hard_relink_v65/mining.py','modular_bytetrack/assignment.py','modular_bytetrack/kalman.py']},bootstrap={f:sha(HERE/f) for f in ['common.py','selective_gate.py','generate_tracker.py','tracker.py','fusion.py','test_fusion.py']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan changed'
 else:save(path,p)
 for f,h in p['sources'].items():assert sha(f)==h
 for r in p['rank_models']+p['base_data']+p['hard_data']:assert sha(r['path'])==r['sha256']
 return p

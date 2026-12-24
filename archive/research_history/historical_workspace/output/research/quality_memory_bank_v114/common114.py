from pathlib import Path
import sys,json,datetime,gzip,pickle,configparser
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'final_three_tracker_comparison_v113'));import common113 as prev
sys.path.insert(0,str(ROOT/'learned_relink_v95'));import common95 as old
save=old.save;write=old.write;sha=old.sha;module=old.module
SEEDS=[20261201,20261202,20261203]
CONFIGS={'quality_k4_o30':dict(capacity=4,overlap_limit=.3),'quality_k8_o30':dict(capacity=8,overlap_limit=.3),'quality_k4_o50':dict(capacity=4,overlap_limit=.5),'quality_k8_o50':dict(capacity=8,overlap_limit=.5),'unfiltered_k4':dict(capacity=4,overlap_limit=1.)}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 t=old.verify();p=prev.verify();models=[];b=json.loads((old.OUT/'selection.json').read_text());deps=[ROOT/x for x in ['frozen_validation_v96/features96.py','frozen_validation_v96/decoder96.py','learned_relink_v95/model95.py','final_three_tracker_comparison_v113/replay113.py','moderate_hard_pilot_v46/native_metrics.py']]
 for s in SEEDS:
  for scene in t['scenes']+[None]:
   f=old.OUT/'models'/f's{s}'/('full.pt' if scene is None else f'oof/{scene}.pt');models.append(dict(seed=s,scene=scene,path=str(f),sha256=sha(f)))
 traces=[dict(scene=s,path=str(ROOT/'box_retention_v101/results/traces'/f'{s}.pkl.gz'),sha256=sha(ROOT/'box_retention_v101/results/traces'/f'{s}.pkl.gz')) for s in p['scenes']]
 d=dict(preflight_sha256=sha(OUT/'preflight.json'),created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objective='Quality-selected bounded appearance bank ONLY in frozen V95 ID relinking; no neural training, detection/motion/association/lifecycle changes.',training_scenes=t['scenes'],train_end=t['train_end'],training_frames=sum(t['train_end'].values()),comparison_scenes=p['scenes'],comparison_frames=2649,excluded=['dancetrack0016','dancetrack0020'],additional_protected=['dancetrack0008','dancetrack0012','dancetrack0015'],models=models,biases={str(s):b[str(s)]['bias'] for s in SEEDS},primary_seed=20261203,configs=CONFIGS,diagnostic_default='quality_k4_o30',quality='Store birth/high/confirmation detections only,score>=.6,valid512Dunitdescriptor,minboxside16px,maxfraction of own box overlapped by anotherhigh-scoreperson<=.3or.5. Quality=score*(1-overlap). At least round(.1fps)frames between accepted references. First2selected observations allowed; afterthatcos>.95duplicatesreplaceclosestonlyifqualityhigher;diverseviewsappenduptocapacitythenreplace lowestquality onlyifhigherquality. Native IDs only,notcanonicalaliases. Entire sidecar retainedpersequence; capacityboundperID,notnumberofIDs.',feature_change='Only V95 relink pair features0/1/2(prototypecosines),3/4(lastselectedcosines),5(maxbankcos),6(last2selectedconsistency),16(memoryageseconds) replaced when bank>=2 AND bothnewhighcrops passedsamequalitygate. Prototypequalityweightednormalizedmean. Querymaxcos/mincosmargin/meanconsistency/oldestgap/maxEMAfields recomputed asapplicable. Original geometry,eligibility,2high requirement,globalno-matchdecoder,bias andcollisionguard unchanged. FallbackoriginalV95features ifbanknotready/targetqualitybad. No memory features to V82tracker/motion.',selection='Original974TRAINprefixframesonly, frozenV95same-sceneOOFmodels3seeds. Baselinefixedbiases1/0/2. Fourqualityconfigs eligible;unfilteredk4diagnosticcontrolnotselectable. Oneglobalconfig must passEVERYsceneANDcombined FN<=same-seedV95,IDSW<=same-seedV95,IDF1>=same-seedV95 forALL3seeds;primaryseed3strictcombinedIDSWlower. PreferprimarylowerIDSW,largerminimumIDF1delta,smallercapacity,stricteroverlap. ElseOFFreuseV95. Lockbeforecomparison. No retraining or later adjustment.',comparison='Onlychosenconfigonreused0023/24/27;all3V95seeds. IfOFF, selected=V95andfixedpredeclaredqualityk4o30rawdiagnosticreportedwithoutpromotion. Noexternaloutcomechoosesconfig/seed/bias. Not independent validation.',runtime='Cached causalV82trace andsameYOLO/OSNetcache. Onlyrelinklayerbenchmark:timedStreamquery+Streamstep+Decoder;bankaddsfeaturebuilder+qualityupdate. First10frameseachsceneexcluded. CPU,Torchthreads1;BLASnotforced. Same baselineStreamsharedbecauseoutputIDsdo notaffectit. Alternatebranchorder. Deepretainedsizeatframe1/every100/final;stream+aliases(+banksidecar)only,notfullV82/model/RSS/temporaryworkspace. WholepipelineestimatedwithfixedV113V82components+newrelinktime,notfreshend-to-endbenchmark.',GT='NoGTinfeatures,quality,memoryupdateor decoder. NativeGT evaluation onlyafterpredictionlock. Memory/action GTauditafterfrozenselection,notusedtotune.',external_traces=traces,cache=p['same_detection_cache'],parent_plan_sha256=sha(prev.OUT/'plan.json'),V95_plan_sha256=sha(old.OUT/'data_plan.json'),dependencies={str(f):sha(f) for f in deps},codes={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common114.py','bank114.py','replay114.py','evaluate114.py','select114.py']})
 assert not set(d['training_scenes'])&set(d['comparison_scenes']);save(OUT/'plan.json',d);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_any_trial=True));return d

def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'preflight.json')==p['preflight_sha256'];old.verify();prev.verify();assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(prev.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(old.OUT/'data_plan.json')==p['V95_plan_sha256']
 for r in p['models']+p['external_traces']+p['cache']:assert sha(r['path'])==r['sha256']
 for f,h in p['dependencies'].items():assert sha(f)==h
 for f,h in p['codes'].items():assert sha(H/f)==h
 assert not (set(p['training_scenes'])|set(p['comparison_scenes']))&set(p['excluded']);return p

def scene(phase,s):
 p=verify()
 if phase=='train':
  inp=next(x for x in old.inputs() if x['sequence']==s);N=p['train_end'][s];fr,st,off,d,v=old.load_scene(s,N);return inp['info']['fps'],N,off,d,v,((fr[f],st.get(f)) for f in range(1,N+1))
 cfg=configparser.ConfigParser();cfg.read(Path(prev.parent.verify()['data_root'])/'train'/s/'seqinfo.ini');fps=float(cfg['Sequence']['frameRate']);N=int(cfg['Sequence']['seqLength']);cp=next(x['path'] for x in p['cache'] if x['sequence']==s)
 import numpy as np
 with np.load(cp) as z:off=z['offsets'].copy();d=z['boxes'].copy();v=z['reid'].copy()
 path=next(x['path'] for x in p['external_traces'] if x['scene']==s)
 def gen():
  with gzip.open(path,'rb') as h:
   for f in range(1,N+1):
    r=pickle.load(h);assert r['frame']==f;b=r['methods']['base'];fr=dict(frame=f,pre=b['pre'],outputs=b['outputs'],events=b['events']);hi=next((x for x in b['stages'] if x['stage']=='high'),None);yield fr,None if hi is None else dict(ids=hi['ids'],predictions=hi['predictions'])
 return fps,N,off,d,v,gen()

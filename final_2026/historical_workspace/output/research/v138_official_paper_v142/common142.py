from pathlib import Path
import sys,json,datetime,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'verified_override_enrichment_v140'));import common140 as parent
sys.path.insert(0,str(ROOT/'final_three_tracker_comparison_v113'));import common113
save=parent.save;write=parent.write;sha=parent.sha
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();r=json.loads((common113.OUT/'plan.json').read_text());inputs=[]
 for seq in q['scenes']:
  a=next(x for x in q['inputs'] if x['scene']==seq);gt=next(x for x in q['GT'] if x['scene']==seq);inputs.append(dict(a,GT=gt['path'],GT_sha256=gt['sha256'],images=str(Path(gt['path']).parent.parent/'img1'),seqinfo=str(Path(gt['path']).parent.parent/'seqinfo.ini')))
 p=dict(verification_amendment='V141 fresh-every-frame OSNet verification stopped for cost before accuracy/GT results. Same immutable caches for full tracking; fresh OSNet frame1/every50/last. Tracking timing allframes; sampledOSNet+allframecommonCNN gives componentestimate only. Old source/results preserved.',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scenes=q['scenes'],inputs=inputs,seeds=q['seeds'],primary_seed=q['primary_seed'],biases=q['biases'],models=q['models'],trained_models=q['trained_models'],checkpoint=r['checkpoint'],rank_checkpoint=r['rank_checkpoint'],official=r['official'],methods=['Official_ByteTrack']+[f'V138_s{s}' for s in q['seeds']],excluded=['dancetrack0016','dancetrack0020'],
  accuracy='Full TRAIN04/05/11 2787frames. Same original-pixel float32 five-column YOLO cached detections; fresh YOLO checked exact everyframe; fresh OSNet exact at frame1/every50/last, all tracking reads same immutable cached vectors. V138 actual live output must match all9 frozenV140V138 full arrays. Official fixed .6high,.7birth,.9match,30buffer,mot20False,scale1,sourcefps; no outputarea/aspectfilter. Native whole-sequence metrics after forward lock; no training/tuning.',
  runtime='CPU1thread, all3scenes,first10frames excluded per scene, allrawtimings. Alternate official/own callorder. Freshprep/YOLO timed everyframe; OSNet sampled frame1/every50/last, samplecost estimated separately. Per-frame pipeline_component_sum_ms is NaN when OSNet not sampled; final total is component estimate. Tracking-only V138 includes motion,rawtracker, snapshot,passive2sReplicaKF/archive,extendedquery+context,foldMLP/guard/decoder,stream/context/replica updates. Official update timed uninstrumented; duplicate tracedofficial pass outputequal. NoGT,export,logging,featureequivalence/deepsize/duplicateobserver in timing. Component sum not separately sustainedFPS. No common detector cost charged twice to own seed; independentseed costs, not3seedensemble.',
  memory='Sample retained online Python/NumPy/Torch state frame1/every100/last, de-duplicate storages, exclude parameters, fullsequencecache, transientworkspaces, outputs,auditlogs,modelhooks. Includes own unboundedhist/gallery/context and officialremovedlist. Separatemodelparameter+bufferstorage; commonYOLO state counted once, ownmotion/OSNet/ranker+perseedheads extra. Neither RSS nor trueallocatorpeak; donotclaim peakprocessmemory. No network/download/newdependencies.',
  position='Precurrentassociation centre predictions. Offline conservative uniqueGT owner must agree last2pastactual detections and currentvalidpedestrianGTpresent. Own coordinates common V138seeds because relinking changes IDs only. Per-methodconditional plus sharedunique(scene,GT,frame,missinggap) cohort and sharedmotionactivegap1..4. ReportEPEpixels andWHnormalizedEPE; sqrt(mean(dx²+dy²)) is2D-RMSE. Gap ismissingobservationcount, notocclusionduration. Post-outputboxes commonmatchedIoU .5 centres additionally separated ifneeded.',
  claim='Repeateddevelopment,notindependenttest/notoriginalpaperYOLOXbenchmark. Whole-trackercomparisonincl lifecycle/appearance/outputgeometry, notisolatedlearnedmotionvsKF causaltest. All3seeds;no bestseedselection; frozennohyperadjustment. No0016/0020orothercomparisonaccess.',
  sources={str(f):sha(f) for f in [Path(r['checkpoint']),Path(r['rank_checkpoint'])]+[Path(x['path']) for x in q['models']+q['trained_models']]+[Path(x['cache']) for x in inputs]+[Path(x['GT']) for x in inputs]+[Path(x['seqinfo']) for x in inputs]},
  archives={str(parent.OUT/'tracking/full_train/MOT17/trackers'/f'V138_s{s}'/'data'/f'{seq}.txt'):sha(parent.OUT/'tracking/full_train/MOT17/trackers'/f'V138_s{s}'/'data'/f'{seq}.txt') for seq in q['scenes'] for s in q['seeds']},
  codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_live_forward=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h
 for f,h in p['sources'].items():assert sha(f)==h
 for f,h in p['official']['sources'].items():assert sha(f)==h
 assert sha(ROOT/'official_replay/run.py')==p['official']['loader_sha256'];return p

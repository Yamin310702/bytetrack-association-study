from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'v138_official_paper_v142'));import common142 as parent
save=parent.save;write=parent.write;sha=parent.sha;module=parent.module
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();p={k:q[k] for k in ['inputs','scenes','seeds','primary_seed','biases','models','trained_models','checkpoint','rank_checkpoint','official','methods','excluded','sources']};refs=[parent.OUT/f for f in ['tracking/full_train/metrics.csv','runtime_summary.csv','pipeline_component_estimates.csv','runtime_environment.json']]
 refs += [parent.OUT/'tracking/full_train/MOT17/trackers'/method/'data'/f'{seq}.txt' for method in p['methods'] for seq in p['scenes']]
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),backend='Apple MPS GPU + CPU NumPy/Kalman/assignment',no_training_or_tuning=True,
  protocol='RepeatV142full2787frames/all3seeds. SameimmutableYOLOdetectionsANDOSNetdescriptorcachesfortrackinginputstocontrolbackendcomparison. FreshYOLO/P3forwardonMPSallframes;NMSonCPU. FreshOSNetonMPSframe1/every50/last59samples;comparecachedCPUdescriptorerrorsbutneverreplacecachedtrackinginputs. MotionROI,ranker,candidate/no-match/person/continuityneuralforwardsonMPS;allNNoutputsbacktoCPUfororiginalguard/assignment. Float32,freezeallevalweights. DoNOTforceMPSoutputsbyte-identical;measurechangesandreevaluateaccuracy. OfficialreceivessamecacheddetectionsandmustexactCPUarchive.',
  timing='CPU1thread,MPSsynchronizebeforeandaftereverytimedblock;includeinput/outputtransfersinneuralblocks. First10frames/sceneexcluded,2757trackingframes/method. Alternateofficial/owncallorderandrotateseeddecoderorder. Tracking-onlyownincludesGPUmotion+CPUrawtracker/GPUranker+context/archive+GPUheads/CPUdecoder. FreshGPUYOLOandOSNetcostsseparate. Fullpipelinecomponentestimateonly(same59OSNetsamplesasV142),notactualsustainedend-to-endGPUdetections/OSNettracking. OSNet/P3numericdiagnosticssummaries,notGTtuning. HistoricalV142CPUtimingsnotfreshpairedreplicates,nosignificanceclaim.',
  validation='Beforefullreplay,GT-freeMPSsmokecheckoneframe/sharedfeatures+OSNet+ranker+head+ROIcompatibility. Recorddeviceavailableoutsidefilesystem-sandbox. PYTORCH_ENABLE_MPS_FALLBACK=0,nomaskingunsupportedkernelerrors. Clearpermission/technicalfailureifunsupported. Nativewhole-sequencemetricslockedafterGT-freepredictions. No0016/0020access. ExistingCPUslidesandnumbersneveroverwritten.',
  position='Captureactualpre-associationpredictioncentreswithlast2pastobservations;sameofflineGTcohortdefinitionsasV142. GPUbackendnumericchangesallowed,notmodeltrainingimprovement.',
  references={str(f):sha(f) for f in refs},dependencies=json.loads((parent.OUT/'dependency_manifest.json').read_text()),codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_GPU_smoke_and_replay=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for key in ['sources','references','dependencies']:
  for f,h in p[key].items():assert sha(f)==h,(key,f)
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p

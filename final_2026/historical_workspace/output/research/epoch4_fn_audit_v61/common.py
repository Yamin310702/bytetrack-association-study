from pathlib import Path
import sys,json,importlib.util
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V58=ROOT/'yolo_unfreeze_v58';V59=ROOT/'yolo_epochs_v59';V60=ROOT/'weak_gap_recovery_v60'
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
base=module('v61_base_common',V58/'common.py');sha,save,write=base.sha,base.save,base.write
sys.path.insert(0,str(HERE))
def prepare():
 old=base.prepare();source=json.loads((V60/'results/plan.json').read_text());inputs=[]
 for e in source['inputs']:
  r=dict(e);weak=V60/'results/cache'/f's{e["seed"]}'/f'{e["sequence"]}.npz';meta=json.loads(weak.with_suffix('.json').read_text());assert sha(weak)==meta['cache_sha256'];r.update(weak_cache=str(weak),weak_cache_sha256=sha(weak));inputs.append(r)
 p=dict(task='Nonmutating full-frame epoch4 FN coverage and matching/lifecycle stage audit',date='2026-12-12',seeds=old['seeds'],rank_models=old['models'],inputs=inputs,source_tracker=str(ROOT/'selective_gap_gate_v48/tracker.py'),source_tracker_sha256=sha(ROOT/'selective_gap_gate_v48/tracker.py'),reference_metrics=str(V59/'results/tracking/validation_development_half'),reference_files={str(V59/'results/tracking/validation_development_half'/f):sha(V59/'results/tracking/validation_development_half'/f) for f in ['metrics.csv','frame_audit.csv','CLEAR_matches.csv']},cohort='Every baseline CLEAR FN among nativepreprocessed markedpedestrianGT on09/13,all3seeds. Ordinaryboxscore>=.10. Geometric support IoU>=.5 versusclean useful support conservativelyuniqueGTowner,noignoredGTIoU>=.5,no substantialmixed-personcrop. Weak.08–.10supportreportedsecondary,notusedbytracker.',source_identity='Verified live source requireslast2observedboxes cleanowner agreement andlatestgallerybox sameowner. Tentativeone-observationownerreportedseparately. First consistent historicalowner paironlydiagnostic,notforcedidentity. Unknownsource isnot proofnotrackexists.',attribution='Captureactualpools/indices/predictions/IoUgates/modelmask/prior/paircorrection/noMatch/netreward/Hungarianpairs/expiry/births,withoutchangingdecisions. For clean supported FN, retain ALL candidate source routes; primary is furthest reached evidenced route: emitted100,positiveassignmentcompetition90,nonpositivescore80,IoUgate70,earlierassignment60,gapscope55,tentativelow50,expiry45,birthconfirmation40,historicaluncertain35,noverifiedsource30. Deterministicties:GTIoU,score,lowerdet/trackID. Not solecause or guaranteedrecoverableFN; multipleroute tags retained.',scope='Descriptiveobservationalaudit,notinterventionorimprovedmodel. Exactarchivedoutputrequiredall6seed-scenes;GTlabelsafterframeupdateonly,notforward/scoringinput;no training,no policychanges,noindependenttest.',code={str(HERE/f):sha(HERE/f) for f in ['common.py','generate_trace.py','trace_tracker.py','trace_support.py','prepare_gt.py','classify.py','audit.py','test_trace.py']})
 p['coordinate_contract']='Native TrackEval GT/tracker boxes areXYWH; audit convertscopies toXYXY. RequireownIoU convertedboxes equalnative similarity_scores everyframe; storednativecache explicitbbox_format marker.'
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked audit plan changed'
 else:save(path,p)
 for e in inputs:
  for k in ['GT','cache','reference_prediction']:assert sha(e[k])==e[{'GT':'GT_sha256','cache':'cache_sha256','reference_prediction':'reference_sha256'}[k]]
 for r in p['rank_models']:assert sha(r['path'])==r['sha256']
 return p

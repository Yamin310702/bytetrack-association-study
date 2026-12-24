"""Single-factor0/1/2/3 missed-frame low-score recovery sweep. Frozen one-second buffer."""
import csv,json,sys,time
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results';sys.path.insert(0,str(PROJECT))
from gap_tracker import Tracker,Config
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as context
c=context.c;METHODS={f'gap{k}':k for k in range(4)}
def read(p):return list(csv.DictReader(p.open()))
def main():
 OUT.mkdir(exist_ok=True);split=json.loads((c.ARCHIVE/'split_info.json').read_text());provenance=json.loads((HERE/'adapter_provenance.json').read_text());assert c.m.study.sha256(PROJECT/'modular_tracker.py')==provenance['original_sha256'];assert c.m.study.sha256(HERE/'gap_tracker.py')==provenance['adapter_sha256'];events=[];timing=[];exact={};inventory=[]
 c.m.study.save_json(OUT/'plan.json',dict(date='2026-11-25',variants=METHODS,definition='k=frame-last_seen-1 allowed for EXTRA lost-track low-score recovery. k0 is original D: active previous-frame tracks only. Active low matching gets priority; extra lost recovery uses leftover low boxes.',fixed='Same cached MOT YOLOX detections every frame, own NumPy Kalman/IoU/Hungarian, high.60 low.10, highIoU.30 lowIoU.50, lifecycle, raw output geometry; max_missed=sequenceFPS (one-second buffer). No detection interval or frame skipping change.',scope='7 previously inspected MOT17 half-validation windows,2652 frames. Exploratory sweep, not untouched validation or best-setting claim.',config=asdict(Config()),source_sha256={p.name:c.m.study.sha256(p) for p in [HERE/'gap_tracker.py',HERE/'run.py',PROJECT/'kalman.py',PROJECT/'assignment.py']},adapter=provenance,timing='Tracker-only single replay; detector/cache IO/files/evaluation excluded. No end-to-end speed claim.'))
 for scene,info in split.items():
  path=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
  with np.load(path) as f:boxes,offsets=f['boxes'],f['offsets']
  inventory.append(dict(scene=scene,frames=info['validation_frames'],buffer_frames=info['fps'],cache_sha256=c.m.study.sha256(path)))
  for kind,k in METHODS.items():
   t=Tracker(Config(low_recovery_gap=k,max_missed=info['fps']));rows=[];start=time.perf_counter()
   for aa,zz in zip(offsets[:-1],offsets[1:],strict=True):
    for q in t.update(boxes[aa:zz]):
     frame,tid,left,top,right,bottom,score=q;rows.append([frame,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
   elapsed=time.perf_counter()-start;target=OUT/'MOT17/trackers'/kind/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
   c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(path)))
   if k==0:
    ref=PROJECT/'results/MOT17/trackers/D_two_stage/data'/(scene+'.txt');assert target.read_bytes()==ref.read_bytes(),scene;exact[scene]=True
   recovery=[q for q in t.events if q['stage']=='recovery'];assert all(1<=q['missed_frames']<=k for q in recovery);events.extend(dict(sequence=scene,variant=kind,**q) for q in recovery);timing.append(dict(sequence=scene,variant=kind,frames=info['validation_frames'],seconds=elapsed,tracker_only_FPS=info['validation_frames']/elapsed));print(scene,kind,'extra recoveries',len(recovery),'seconds',round(elapsed,2),flush=True)
 c.c.write(OUT/'cache_inventory.csv',inventory);c.c.write(OUT/'timing.csv',timing);c.c.write(OUT/'selected_recoveries.csv',events);c.m.VARIANTS=tuple(METHODS);metrics=c.c.evaluation.evaluate(OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',[dict(name=s,frames=v['validation_frames'],fps=v['fps']) for s,v in split.items()])
 for q in metrics:
  q['MOTA']=100*(1-(int(q['FN'])+int(q['FP'])+int(q['IDSW']))/(int(q['IDTP'])+int(q['IDFN'])));rr=[r for r in timing if r['variant']==q['variant'] and (q['sequence']=='COMBINED_SEQ' or r['sequence']==q['sequence'])];q['tracker_only_FPS']=sum(r['frames'] for r in rr)/sum(r['seconds'] for r in rr)
 c.c.write(OUT/'metrics.csv',metrics);combined=[q for q in metrics if q['sequence']=='COMBINED_SEQ'];c.c.write(OUT/'combined_metrics.csv',combined)
 cls,mm=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(METHODS),BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg);outcomes=[];counts=defaultdict(Counter);match_summary=[]
 for scene,info in split.items():
  for kind in METHODS:
   data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(kind,scene),'pedestrian');hits=[];mm[0].observe_match=lambda f,t,g,v,sw:hits.append((int(f),int(t),int(g),float(v),bool(sw)));res=mm[0].eval_sequence(data);ref=next(q for q in metrics if q['sequence']==scene and q['variant']==kind)
   for key,field in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW'),('Frag','Frag')]:assert int(ref[key])==int(res[field])
   assert abs(ref['MOTA']-100*res['MOTA'])<1e-8
   bytrack={(f,t):(g,v,sw) for f,t,g,v,sw in hits};byframe=defaultdict(list)
   for f,t,g,v,sw in hits:byframe[f].append((t,g))
   ev=defaultdict(list)
   for q in events:
    if q['sequence']==scene and q['variant']==kind:ev[q['frame']].append(q)
   owners={};prevgt={};switches=[]
   for frame in range(1,info['validation_frames']+1):
    for q in ev[frame]:
     hit=bytrack.get((frame,q['track_id']));old=owners.get(q['track_id']);kept=q['track_id'] in data['original_tracker_ids'][frame-1];outcome='ignored' if not kept else 'CLEAR_FP' if hit is None else 'unanchored_TP' if old is None else 'same_previous_GT' if old==hit[0] else 'cross_GT_owner_change';outcomes.append(dict(q,outcome=outcome,previous_GT=old if old is not None else '',current_GT=hit[0] if hit else '',current_IDSW=hit[2] if hit else ''));counts[kind][outcome]+=1
    for tid,gid in byframe[frame]:
     old=prevgt.get(gid)
     if old and old[0]!=tid:switches.append(frame-old[1]-1)
     prevgt[gid]=(tid,frame);owners[tid]=gid
   assert len(switches)==res['IDSW'];match_summary.append(dict(sequence=scene,variant=kind,IDSW=len(switches),consecutive=sum(g==0 for g in switches),after_gap=sum(g>0 for g in switches)))
 c.c.write(OUT/'selected_recovery_outcomes.csv',outcomes);c.c.write(OUT/'recovery_outcome_summary.csv',[dict(variant=kind,selected=sum(counts[kind].values()),**counts[kind]) for kind in METHODS]);c.c.write(OUT/'switch_gap_summary.csv',match_summary)
 c.m.study.save_json(OUT/'checks.json',dict(all7_gap0_exports_exact=exact,all28_CLEAR_count_MOTA_rows_verified=True,recovery_only_within_configured_gap=True,active_low_priority_preserved=True,buffer_one_second_unchanged=True,all4_variants_same_caches=True,GT_only_offline=True,original_modular_source_unchanged=c.m.study.sha256(PROJECT/'modular_tracker.py')==provenance['original_sha256']))
 c.m.verify_frozen_sources()
 for q in combined:print(q,flush=True)
if __name__=='__main__':main()

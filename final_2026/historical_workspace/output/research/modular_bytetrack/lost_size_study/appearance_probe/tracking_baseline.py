"""Stage2 frozen-appearance tracking ablations and inner-only setting selection."""
import csv,io,json,shutil
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np
import common as a
from appearance_tracker import Tracker,Config,appearance_assignment
from probe_tracker import Tracker as Reference

OUT=a.OUT/'tracking_baseline'
SETTINGS={
 'F1_reference':{},
 'strict_weight025':dict(weight=.25),
 'strict_weight050':dict(weight=.5),
 'strict_weight025_cos050':dict(weight=.25,cosine_floor=.5),
 'broad_cos070_margin005':dict(broad_floor=.7,margin=.05),
 'broad_cos080_margin005':dict(broad_floor=.8,margin=.05),
 'broad_cos090_margin005':dict(broad_floor=.9,margin=.05),
 'broad_cos080_no_margin':dict(broad_floor=.8,margin=0.),
 'broad_cos080_gap1':dict(broad_floor=.8,margin=.05,broad_gap=1),
}

def protocol():
 return dict(stage='2 / simple frozen-appearance tracking; no trained MLP and no GRU correction',settings=SETTINGS,
  decision_after_stage1='Primary EMA local mixed-query top1 162/176 versus IoU151/176. Fixed nine-setting grid declared before any stage2 tracking result.',
  gallery='Same past-only high/birth/confirmation EMA as stage1; low/extra recovery never updates even if its detector score is high. Missing/invalid gallery falls back to ordinary IoU matching in strict stages; no extra recovery without valid gallery.',
  strict='Same original IoU admission and stages; quality=(1-w)*IoU+w*(cos+1)/2 for previously-lost tracks only. Optional cosine>=.5 gate. Own cardinality-first assignment unchanged.',
  broad='Extra pass after all original matching and tentative confirmation, before births. Previously-lost confirmed tracks only, unused valid detections, broad motion pool exactly stage1. Explicit Hungarian unmatched dummies: real cost=-log cosine, unmatched=-log floor. Optional mutual row+column cosine margin over all broad eligible competitors.',
  invariants='Same frozen YOLOv8n caches, KF x/P math, original gates, ordinary stages/lifecycle and raw detection output boxes. Extra pass deliberately extends recovery scope; do not attribute broad gains to descriptor alone.',
  selection='Same7 outer-scene folds. Backbone frozen/no optimizer; other4 training scenes unused. Choose setting on2 inner validation whole-scenes only by combined IDF1,HOTA,fewerIDSW,fewer changes,lower weight,lower cosine floor. No outer score used. All9 fixed results reported plus OOF inner-selected pipeline.',
  metrics='Whole-sequence CLEAR,HOTA,audited Identity; correct sequence combiners, no mean frame/chunk HOTA/IDF1.',
  sources={str(p):a.sha(p) for p in [a.HERE/'appearance_tracker.py',a.HERE/'tracking_baseline.py',a.HERE/'common.py',a.STUDY/'size_tracker.py',a.PROJECT/'kalman.py',a.PROJECT/'assignment.py']},
  note='Retrospective previously inspected scenes; no confidence intervals and no globally best setting claim.')


def tests():
 s=np.array([[.91,.8],[.79,.95]]);assert appearance_assignment(s,np.ones((2,2),bool),.8,.05)==[(0,0),(1,1)]
 assert appearance_assignment(np.array([[.79]]),np.ones((1,1),bool),.8,0)==[]
 assert appearance_assignment(np.array([[.9,.89]]),np.ones((1,2),bool),.8,.05)==[]
 assert len(appearance_assignment(np.array([[.9],[.89]]),np.ones((2,1),bool),.8,0))==1
 rng=np.random.default_rng(102);cfg=Config(low_recovery_gap=1,hold_lost_size=True);ref=Reference(cfg);control=Tracker(cfg);missing=Tracker(cfg,weight=.5,cosine_floor=.5,broad_floor=.8)
 for frame in range(150):
  n=int(rng.integers(0,6));xy=rng.uniform(0,120,(n,2));d=np.c_[xy,xy+[40,100],rng.uniform(.1,1,n)];out=ref.update(d);assert out==control.update(d)==missing.update(d)
  for old,new in zip(ref.tracks,control.tracks,strict=True):assert np.array_equal(old.filter.x,new.filter.x) and np.array_equal(old.filter.P,new.filter.P)
  ref.events.clear();control.events.clear();missing.events.clear()
 return dict(unmatched_low_cosine_rejected=True,ambiguous_margin_rejected=True,one_to_one_verified=True,zero_and_missing_features_150frames_exact=True)


def replay():
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());events=[];inventory=[]
 for scene,info in split.items():
  cache=a.SOURCE/'cache'/(scene+'.npz');fp=a.OUT/'features'/(scene+'.npz');md=json.loads(fp.with_suffix('.json').read_text());assert a.sha(cache)==md['cache_sha256'] and a.sha(fp)==md['feature_sha256']
  with np.load(cache) as z:boxes,offsets=z['boxes'],z['offsets']
  with np.load(fp) as z:vectors=z['reid'];assert np.array_equal(z['offsets'],offsets)
  for name,kwargs in SETTINGS.items():
   tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),**kwargs);rows=[];nextra=0
   for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
    for f,tid,x,y,r,b,s in tracker.update(boxes[lo:hi],vectors[lo:hi]):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
    nextra+=len(tracker.appearance_events);events.extend(dict(sequence=scene,variant=name,**q) for q in tracker.appearance_events)
    tracker.events.clear();tracker.appearance_events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
   path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   if name=='F1_reference':assert path.read_bytes()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
   a.save(path.with_suffix('.json'),dict(cache_sha256=a.sha(cache),feature_sha256=a.sha(fp),prediction_sha256=a.sha(path),settings=kwargs))
   inventory.append(dict(sequence=scene,variant=name,frames=tracker.frame,outputs=len(rows),extra_recoveries=nextra))
  print(scene,'all9 appearance settings replayed',flush=True)
 a.write(OUT/'replay_inventory.csv',inventory);a.write(OUT/'extra_recovery_events.csv',events);return split


def evaluate(split):
 cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(SETTINGS),BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});dataset=cls(cfg)
 results={};audit={};ids={}
 for name in SETTINGS:
  result={m.get_name():{} for m in metrics};frame_rows=[];switches=[]
  for scene,info in split.items():
   data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,scene),'pedestrian');hits=defaultdict(dict)
   metrics[0].observe_match=lambda f,t,g,v,sw:hits[int(f)].__setitem__(int(g),(int(t),float(v),bool(sw)))
   result['CLEAR'][scene]=metrics[0].eval_sequence(data);result['HOTA'][scene]=metrics[1].eval_sequence(data);result['Identity'][scene]=a.c.c.evaluation.identity_evaluate(data);last={};totals=Counter()
   for frame in range(1,info['validation_frames']+1):
    tp=len(hits[frame]);fn=len(data['gt_ids'][frame-1])-tp;fp=len(data['tracker_ids'][frame-1])-tp;sw=sum(q[2] for q in hits[frame].values());totals.update(FP=fp,FN=fn,IDSW=sw)
    frame_rows.append(dict(sequence=scene,variant=name,frame=frame,TP=tp,FN=fn,FP=fp,IDSW=sw))
    for gid,(tid,ov,changed) in hits[frame].items():
     if changed:switches.append(dict(sequence=scene,variant=name,frame=frame,original_frame=info['first_original_frame']+frame-1,gt_id=gid,previous_track_id=last[gid][0],new_track_id=tid,matched_output_gap=frame-last[gid][1]-1))
     last[gid]=(tid,frame)
   for key,field in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert totals[key]==int(result['CLEAR'][scene][field])
  results[name]=result;audit[name]=frame_rows;ids[name]=switches;print(name,'actual tracking evaluated',flush=True)
 folds=json.loads((a.STUDY/'residual_gru/results/plan.json').read_text())['folds'];sweep=[];choices=[];selected={m.get_name():{} for m in metrics};selected_audit=[];selected_ids=[]
 def combine(result,scenes):return {m.get_name():m.combine_sequences({s:result[m.get_name()][s] for s in scenes}) for m in metrics}
 def row(combined):
  clear,hota,ident=[combined[n] for n in ['CLEAR','HOTA','Identity']]
  return dict(FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])))
 for fold in folds:
  candidates=[]
  for name in SETTINGS:
   q=dict(test_scene=fold['test'],validation_scenes=';'.join(fold['validation']),setting=name,**row(combine(results[name],fold['validation'])));sweep.append(q);candidates.append(q)
  def priority(q):
   p=SETTINGS[q['setting']];changes=len(p);return (q['IDF1'],q['HOTA'],-q['IDSW'],-changes,-p.get('weight',0),-p.get('broad_floor',-1))
  best=max(candidates,key=priority);choices.append(best);scene=fold['test'];name=best['setting']
  for m in metrics:selected[m.get_name()][scene]=results[name][m.get_name()][scene]
  selected_audit.extend(dict(q,variant='Appearance_inner_selected') for q in audit[name] if q['sequence']==scene);selected_ids.extend(dict(q,variant='Appearance_inner_selected') for q in ids[name] if q['sequence']==scene)
  source=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');target=OUT/'MOT17/trackers/Appearance_inner_selected/data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
 results['Appearance_inner_selected']=selected;audit['Appearance_inner_selected']=selected_audit;ids['Appearance_inner_selected']=selected_ids
 rows=[]
 for name,result in results.items():
  for scene in split:rows.append(dict(sequence=scene,variant=name,**row({m.get_name():result[m.get_name()][scene] for m in metrics})))
  rows.append(dict(sequence='COMBINED_SEQ',variant=name,**row(combine(result,list(split)))))
 baseline=next(q for q in rows if q['sequence']=='COMBINED_SEQ' and q['variant']=='F1_reference');assert abs(baseline['IDF1']-44.40003240878278)<1e-8 and baseline['IDSW']==78 and baseline['FN']==35318
 a.write(OUT/'metrics.csv',rows);a.write(OUT/'combined_metrics.csv',[q for q in rows if q['sequence']=='COMBINED_SEQ']);a.write(OUT/'inner_validation_sweep.csv',sweep);a.write(OUT/'selected_settings.csv',choices);a.write(OUT/'frame_audit.csv',[q for v in audit.values() for q in v]);a.write(OUT/'IDSW_events.csv',[q for v in ids.values() for q in v])
 assert sum(len(v) for v in audit.values())==26520
 for q in rows:
  if q['sequence']=='COMBINED_SEQ':print(q,flush=True)


def main():
 a.verify();OUT.mkdir(exist_ok=True);plan=protocol();path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==plan
 else:a.save(path,plan)
 check=tests();split=replay();evaluate(split);assert protocol()==plan;a.c.m.verify_frozen_sources()
 a.save(OUT/'checks.json',dict(unit_controls=check,settings_replayed=9,all7_F1_exports_byte_exact=True,all9_settings_all2652frames=True,inner_only_setting_selection=True,correct_whole_sequence_combiners=True,complete_frame_rows=26520,no_backbone_or_head_training=True,GT_never_used_in_runtime_tracker=True,pristine_holdout=False))


if __name__=='__main__':main()

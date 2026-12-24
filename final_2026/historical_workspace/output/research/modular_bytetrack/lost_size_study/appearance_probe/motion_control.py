"""Post-hoc attribution control, never used to reselect primary appearance settings."""
import csv,json,shutil
from collections import Counter,defaultdict
import numpy as np
import common as a
from motion_control_tracker import Tracker,Config
OUT=a.OUT/'motion_control'
SETTINGS={'F1_reference':{},'center_floor030':dict(broad_floor=.3,margin=.05),'center_floor050':dict(broad_floor=.5,margin=.05),'center_floor070':dict(broad_floor=.7,margin=.05),'center_floor090':dict(broad_floor=.9,margin=.05),'center_floor050_no_margin':dict(broad_floor=.5,margin=0.)}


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
 assert sum(len(v) for v in audit.values())==2652*(len(SETTINGS)+1)
 for q in rows:
  if q['sequence']=='COMBINED_SEQ':print(q,flush=True)

def main():
 a.verify();OUT.mkdir(exist_ok=True)
 plan=dict(purpose='Exploratory attribution control added after primary9-setting results; never used to retune the appearance pipeline.',settings=SETTINGS,similarity='exp(-.5*(normalized center distance)^2), no appearance information in extra recovery score',same='Same existing matching, extra pass order, broad distance/size candidates, available-feature mask, retained tracks, KF, dummy unmatched costs, margin implementation and gallery availability as appearance counterpart. EMA computed but unused in control decisions.',selection='Each outer scene setting selected on same2 inner scenes only; whole-sequence combined IDF1/HOTA,then IDs and conservative ties.',sources={str(p):a.sha(p) for p in [a.HERE/'motion_control.py',a.HERE/'motion_control_tracker.py']})
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:a.save(p,plan)
 split=replay();evaluate(split)
 assert plan['sources']=={str(p):a.sha(p) for p in [a.HERE/'motion_control.py',a.HERE/'motion_control_tracker.py']}
 a.save(OUT/'checks.json',dict(all6_fixed_settings_all2652frames=True,all7_F1_controls_exact=True,inner_only_selection=True,complete_frame_rows=18564,appearance_values_not_used_in_control_scores=True,exploratory_posthoc_attribution=True))

if __name__=='__main__':main()

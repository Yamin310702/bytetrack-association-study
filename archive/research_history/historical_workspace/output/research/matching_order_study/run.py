"""Matching pool/order ablation with two fixed initialization settings."""
import csv,difflib,importlib.util,json,sys
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('matching_order_birth_context',ROOT/'birth_activation_study/run.py')
b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b)
c=b.c
old='''        for row, col in assign(self.tracks, high, predictions, .30, [0.60] * len(self.tracks)):
            track, detection = self.tracks[row], high[col]
            track.update(detection, self.frame, high=True)
            seen_tracks.add(track.id)
            used_high.add(col)
            outputs.append(Observation(track.id, detection, "high"))'''
new='''        def high_stage(group):
            indices = [i for i in range(len(high)) if i not in used_high]
            candidates = [high[i] for i in indices]
            for row, col in assign(group, candidates, predictions, .30, [0.60] * len(group)):
                track, detection = group[row], candidates[col]
                track.update(detection, self.frame, high=True)
                seen_tracks.add(track.id)
                used_high.add(indices[col])
                outputs.append(Observation(track.id, detection, "high"))
        confirmed_pool = [t for t in self.tracks if t.confirmed]
        tentative_pool = [t for t in self.tracks if not t.confirmed]
        if POOL_POLICY == "joint":
            high_stage(self.tracks)
        else:
            high_stage(confirmed_pool)
            if POOL_POLICY == "high_priority":
                high_stage(tentative_pool)'''
assert b.patched.count(old)==1
source=b.patched.replace(old,new)
anchor='''            # Confirm a newly created track with a second observation when'''
assert source.count(anchor)==1
source=source.replace(anchor,'''            if POOL_POLICY == "official_order":
                high_stage(tentative_pool)
'''+anchor)
CONFIGS={'joint060':(.6,False,'joint'),'joint070_start':(.7,True,'joint'),
 'priority060':(.6,False,'high_priority'),'priority070_start':(.7,True,'high_priority'),
 'ordered060':(.6,False,'official_order'),'ordered070_start':(.7,True,'official_order')}
REFS={'joint060':(ROOT/'birth_activation_study/results','baseline060'),
      'joint070_start':(ROOT/'birth_activation_study/results','birth070_firstframe'),
      'priority060':(c.OUT,'confirmed_first')}
def create(name,fps):
 spec=importlib.util.spec_from_loader('pool_adapter_'+name,loader=None);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
 mod.EXPERIMENT_BIRTH_FLOOR,mod.EXPERIMENT_FIRST_FRAME,mod.POOL_POLICY=CONFIGS[name]
 exec(compile(source,str(HERE/'tracker_adapter.py'),'exec'),mod.__dict__)
 return mod,mod.Tracker('fixed-010',buffer=fps)
def controls():
 a=np.array([0.,0.,40.,100.]);bb=a+np.array([25.,0.,25.,0.]);cc=a+np.array([20.,0.,20.,0.])
 for name,(_,_,policy) in CONFIGS.items():
  mod,t=create(name,30)
  for box in [a,a,bb]:t.update([mod.Detection(box.copy(),.9)])
  result=t.update([mod.Detection(cc.copy(),.9)])
  assert result[0].track_id==(2 if policy=='joint' else 1)
 return True
def main():
 assert controls();cv2.setNumThreads(2);c.m.verify_frozen_sources();OUT.mkdir(exist_ok=True)
 (HERE/'tracker_adapter.py').write_text(source)
 (HERE/'matching_order.diff').write_text(''.join(difflib.unified_diff(b.patched.splitlines(True),source.splitlines(True),fromfile='birth_activation_adapter.py',tofile='matching_order_adapter.py')))
 split=json.loads((c.ARCHIVE/'split_info.json').read_text());infos=[dict(name=s,frames=r['validation_frames'],fps=r['fps']) for s,r in split.items()];work=c.OUT/'inputs/mot_ablation_pipeline'
 plan=dict(configs=CONFIGS,scope='Seven inspected MOT17 half-val windows, 2652 frames. Frozen detector caches and audited GT/evaluator.',
  intervention='Only high-stage pool priority and placement of tentative high matching. Confirmed pool includes active and retained-lost tracks. It does not prioritize active over lost.',
  policies={'joint':'All retained tracks compete for high boxes together, then confirmed low.',
   'high_priority':'Confirmed high, tentative high, confirmed low.',
   'official_order':'Confirmed high, confirmed low, tentative high.'},
  unchanged='No score fusion. Original cardinality-first IoU assignment, high score >=.60/IoU .30, low .10/IoU .50, Q/R, state cxcywh, raw detection output and buffer unchanged.',
  hypothesis='Isolate priority separately from initialization. Also check whether moving tentative-high after confirmed-low changes results when their detection pools and tracks are disjoint.',
  limitations='Only pool/order alignment. Official score boundaries, score-fused cost/limits, xyah state, unconfirmed gate and other lifecycle/output rules remain different. No independent validation.',
  source_hashes={str(p):c.m.study.sha256(p) for p in [Path(__file__),c.m.PROJECT/'tracker.py',ROOT/'birth_activation_study/run.py',HERE/'tracker_adapter.py',c.c.BASE/'identity_safe.py']})
 plan=json.loads(json.dumps(plan));p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:c.m.study.save_json(p,plan)
 exact={};pairs={};startup=[]
 for info in infos:
  scene=info['name'];cache=work/'cache'/(scene+'.npz')
  with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
  for name in CONFIGS:
   mod,t=create(name,info['fps']);rows=[]
   for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    obs=t.update([mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:z]])
    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
    for o in obs:
     x,y,r,bot=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bot-y,o.detection.score,-1,-1,-1])
    if frame<=3:startup.append(dict(sequence=scene,variant=name,frame=frame,outputs=len(obs)))
   path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(cache)))
   if name in REFS:
    root,oldname=REFS[name];reference=root/'MOT17/trackers'/oldname/'data'/(scene+'.txt')
    record=json.loads(reference.with_suffix('.json').read_text())
    assert c.m.study.sha256(reference)==record['prediction_sha256'] and c.m.study.sha256(cache)==record['cache_sha256']
    assert path.read_bytes()==reference.read_bytes(),(scene,name)
    exact[scene+'/'+name]=True
  for init in ['060','070_start']:
   a=OUT/'MOT17/trackers'/('priority'+init)/'data'/(scene+'.txt')
   z=OUT/'MOT17/trackers'/('ordered'+init)/'data'/(scene+'.txt')
   pairs[scene+'/'+init]=a.read_bytes()==z.read_bytes()
  print(scene,'six variants replayed, three prior controls exact',flush=True)
 c.m.VARIANTS=('priority070_start','ordered060','ordered070_start')
 metrics=c.c.evaluation.evaluate(OUT,'MOT17',work,infos)
 for name,(root,old) in REFS.items():
  file=root/('priority_metrics.csv' if name=='priority060' else 'metrics.csv')
  metrics.extend(dict(r,variant=name) for r in csv.DictReader(file.open()) if r['variant']==old)
 assert len(metrics)==48
 c.c.write(OUT/'metrics.csv',metrics)
 combined=[r for r in metrics if r['sequence']=='COMBINED_SEQ']
 official=next(r for r in csv.DictReader((c.OUT/'combined_comparison.csv').open()) if r['variant']=='official_reference');combined.append(official)
 c.c.write(OUT/'combined_metrics.csv',combined);c.c.write(OUT/'startup.csv',startup)
 c.m.verify_frozen_sources()
 c.m.study.save_json(OUT/'checks.json',dict(behavioral_controls=True,all_21_prior_exports_exact=exact,
  stage_order_pair_exports_equal=pairs,unique_outputs=True,audited_identity=True,metric_rows=48,original_sources_unchanged=True))
 for r in combined:print(r,flush=True)
if __name__=='__main__':main()

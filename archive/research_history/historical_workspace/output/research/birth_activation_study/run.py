"""2x2 birth-floor / first-frame activation ablation on frozen MOT detections."""
import csv,difflib,importlib.util,io,json,sys
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('birth_study_context',ROOT/'detector_pipeline_swap/run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
source=(c.m.PROJECT/'tracker.py').read_text()
before='''                self.tracks.append(Track(self.next_id, detection, self.frame))
                self.next_id += 1'''
after='''                if detection.score < EXPERIMENT_BIRTH_FLOOR:
                    continue
                newborn = Track(self.next_id, detection, self.frame)
                self.tracks.append(newborn)
                self.next_id += 1
                if EXPERIMENT_FIRST_FRAME and self.frame == 1:
                    newborn.confirmed = True
                    outputs.append(Observation(newborn.id, detection, "birth_first_frame"))'''
assert source.count(before)==1
patched=source.replace(before,after)
CONFIGS={'baseline060':(.60,False),'birth070':(.70,False),'firstframe060':(.60,True),'birth070_firstframe':(.70,True)}
def create(name,fps):
 spec=importlib.util.spec_from_loader('birth_adapter_'+name,loader=None)
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
 mod.EXPERIMENT_BIRTH_FLOOR,mod.EXPERIMENT_FIRST_FRAME=CONFIGS[name]
 exec(compile(patched,str(HERE/'tracker_adapter.py'),'exec'),mod.__dict__)
 return mod,mod.Tracker('fixed-010',buffer=fps)
def controls():
 b=np.array([0.,0.,40.,100.])
 for name,(floor,first) in CONFIGS.items():
  mod,t=create(name,30);D=lambda score:mod.Detection(b.copy(),score)
  obs=t.update([D(.65)])
  assert len(t.tracks)==int(floor<=.65)
  assert len(obs)==int(first and floor<=.65)
  mod,t=create(name,30)
  obs=t.update([D(.9)])
  assert bool(obs)==first
  assert t.update([D(.9)])[0].track_id==1
  # A raised birth threshold must not discard .65 updates of an existing ID.
  assert t.update([D(.65)])[0].track_id==1
  assert t.update([D(.2)])[0].track_id==1
  mod,t=create(name,30)
  for _ in range(3):assert not t.update([D(.2)])
  mod,t=create(name,30)
  assert bool(t.update([D(.70)]))==first
  assert len(t.tracks)==1
  mod,t=create(name,30);t.update([D(.9)]);t.update([])
  distant=mod.Detection(b+1000.,.9)
  assert not t.update([distant]) # later births stay tentative
 return True

def main():
 assert controls();cv2.setNumThreads(2);c.m.verify_frozen_sources();OUT.mkdir(exist_ok=True)
 (HERE/'tracker_adapter.py').write_text(patched)
 (HERE/'birth_activation.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),patched.splitlines(True),fromfile='frozen_original_tracker.py',tofile='tracker_adapter.py')))
 split=json.loads((c.ARCHIVE/'split_info.json').read_text());work=c.OUT/'inputs/mot_ablation_pipeline'
 infos=[dict(name=s,frames=r['validation_frames'],fps=r['fps']) for s,r in split.items()]
 plan=dict(scope='Seven previously inspected MOT17 half-val windows, 2652 frames. Same frozen MOT detector caches.',
  configs=CONFIGS,intervention='Only unmatched high-box births and initial-frame activation. Existing high >=.60, low .10, IoUs .30/.50, joint pool, Q/R, raw detector output and buffer remain unchanged.',
  boundary='Birth is >= selected floor. First-frame activation only affects newly born tracks at local frame 1, not later births.',
  hypothesis='Measure how two identified initialization differences affect the official/custom gap. No assumption of overall improvement or exact equivalence.',
  design='2x2 factorial, no parameter search. Whole-sequence tracking and audited evaluation. GT only evaluates outputs.',
  official='Fresh official replay already reproduced archived outputs exactly. Its audited metrics may be reused.',
  source_hashes={str(p):c.m.study.sha256(p) for p in [Path(__file__),c.m.PROJECT/'tracker.py',HERE/'tracker_adapter.py',ROOT/'official_replay/results/checks.json',c.c.BASE/'identity_safe.py']})
 plan=json.loads(json.dumps(plan));p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:c.m.study.save_json(p,plan)
 refs=list(csv.DictReader((c.OUT/'combined_comparison.csv').open()))
 assert json.loads((ROOT/'official_replay/results/checks.json').read_text())['all_seven_archives_exact']
 checks={};startup=[]
 for info in infos:
  scene=info['name'];cache=work/'cache'/(scene+'.npz')
  baseline=c.OUT/'MOT17/trackers/mot_ablation_pipeline/data'/(scene+'.txt')
  meta=json.loads(baseline.with_suffix('.json').read_text())
  assert c.m.study.sha256(cache)==meta['cache_sha256'] and c.m.study.sha256(baseline)==meta['prediction_sha256']
  with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
  for name in CONFIGS:
   mod,t=create(name,info['fps']);rows=[]
   original=c.m.original.Tracker('fixed-010',buffer=info['fps']) if name=='baseline060' else None
   for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    ds=[mod.Detection(r[:4].copy(),float(r[4])) for r in boxes[a:b]]
    obs=t.update(ds)
    assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
    if original is not None:
     old=original.update(ds)
     assert [(o.track_id,tuple(o.detection.xyxy),o.detection.score) for o in obs]==[(o.track_id,tuple(o.detection.xyxy),o.detection.score) for o in old]
    for o in obs:
     x,y,r,bottom=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
    if frame<=3:startup.append(dict(sequence=scene,variant=name,local_frame=frame,outputs=len(obs),confirmed=sum(k.confirmed for k in t.tracks),tentative=sum(not k.confirmed for k in t.tracks)))
   target=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
   c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(cache)))
   if original is not None:assert target.read_bytes()==baseline.read_bytes();checks[scene]=True
  print(scene,'four variants replayed; unchanged control exact',flush=True)
 c.m.VARIANTS=tuple(CONFIGS)
 metrics=c.c.evaluation.evaluate(OUT,'MOT17',work,infos)
 c.c.write(OUT/'metrics.csv',metrics)
 combined=[r for r in metrics if r['sequence']=='COMBINED_SEQ']
 for r in combined:
  if r['variant']=='baseline060':
   old=next(x for x in refs if x['variant']=='mot_ablation_pipeline')
   for k in ['FP','FN','IDSW','Frag','IDF1','HOTA','IDTP','IDFP','IDFN']:assert abs(float(r[k])-float(old[k]))<1e-8
 official=next(x for x in refs if x['variant']=='official_reference')
 combined.append(dict(official,variant='official_reference'))
 c.c.write(OUT/'combined_metrics.csv',combined);c.c.write(OUT/'startup.csv',startup)
 base=next(r for r in combined if r['variant']=='baseline060');deltas=[]
 for r in combined:
  deltas.append(dict(variant=r['variant'],**{'delta_'+k:float(r[k])-float(base[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
 c.c.write(OUT/'deltas_vs_baseline.csv',deltas)
 c.m.verify_frozen_sources()
 c.m.study.save_json(OUT/'checks.json',dict(behavioral_controls_passed=True,all_seven_baseline_controls_exact=checks,audited_identity=True,baseline_metrics_reproduced=True,original_sources_unchanged=True,unique_outputs=True,frames=2652,metric_rows=len(metrics)))
 text='BIRTH AND FIRST-FRAME ACTIVATION STUDY\n\nSame detector, same 2652 inspected MOT17 frames, two controlled changes only.\n'
 text+='variant, FP, FN, IDSW, Frag, IDF1, HOTA\n'
 for r in combined:text+=', '.join(str(r[k]) if k not in ('IDF1','HOTA') else f'{float(r[k]):.4f}' for k in ['variant','FP','FN','IDSW','Frag','IDF1','HOTA'])+'\n'
 text+='\nInterpretation: compare each change against baseline and compare both changes jointly. These changes do not align Kalman state, score fusion, assignment or output geometry. Better aggregate scores do not prove algorithm equivalence. First-frame activation also changes which tracks may use low-score matching on frame 2.\n'
 text+='GT is used only for offline evaluation. This is development data, not independent validation. All original code and results remain unchanged.\n'
 (OUT/'report.txt').write_text(text)
 for r in combined:print(r,flush=True)
if __name__=='__main__':main()

"""Reserve high boxes only for strong-IoU active matches, then joint fallback."""
import csv
import difflib
import importlib.util
import io
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
c=load('strong_active_context',HERE/'run.py')
p=load('strong_active_previous',HERE/'priority.py')

def main():
    source=(HERE/'priority.py').read_text()
    signature='def __init__(self,buffer=30,priority=True,score_fusion=False):'
    assert source.count(signature)==1
    modified=source.replace(signature,'def __init__(self,buffer=30,priority=True,score_fusion=False,strong_priority=True):')
    modified=modified.replace('self.buffer=buffer;self.priority=priority;self.score_fusion=score_fusion',
        'self.buffer=buffer;self.priority=priority;self.score_fusion=score_fusion\n        self.strong_priority=strong_priority;self.strong_priority_matches=0')
    line='        groups=([t for t in self.tracks if t.confirmed],[t for t in self.tracks if not t.confirmed]) if self.priority else (self.tracks,)'
    assert modified.count(line)==1
    prefix='''        # Reserve only high boxes with a strong IoU match to an active track.
        # Remaining active tracks can still compete jointly with lost tracks.
        if self.priority and self.strong_priority:
            stable=[t for t in self.tracks if t.confirmed and t.last_seen==self.frame-1]
            pairs=assign(stable,high,predictions,.50,[.60]*len(stable),self.score_fusion)
            for row,col in pairs:
                t,d=stable[row],high[col];t.update(d,self.frame,high=True)
                seen.add(t.id);used_high.add(col);outputs.append(base.Observation(t.id,d,'high'))
                self.strong_priority_matches+=1
        groups=([t for t in self.tracks if t.confirmed and t.id not in seen],[t for t in self.tracks if not t.confirmed]) if self.priority else (self.tracks,)'''
    modified=modified.replace(line,prefix)
    path=HERE/'strong_active.py'
    if path.exists():assert path.read_text()==modified
    else:path.write_text(modified)
    (HERE/'strong_active_change.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),modified.splitlines(True),fromfile='priority.py',tofile='strong_active.py')))
    new=load('strong_active_implementation',path)
    assert p.controls() and new.controls()
    a=np.array([0.,0.,40.,100.]);b=a+np.array([25.,0.,25.,0.])
    # A weak active match (.455) stays in joint fallback; a strong active match
    # (.509) receives priority. These are policy tests, not GT correctness claims.
    for dx,want in ((10.,1),(12.,2)):
        tracker=new.Tracker(score_fusion=True)
        for box in (a,a,b,b):tracker.update([new.base.Detection(box.copy(),.9)])
        out=tracker.update([new.base.Detection(a+np.array([dx,0.,dx,0.]),.9)])
        assert len(out)==1 and out[0].track_id==want
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    plan=dict(scope='Exploratory single fixed strong-active priority rule on the same inspected MOT17 half-val frames; no parameter sweep or held-out claim.',
        intervention='First reserve high detections (score>=.60) for active confirmed tracks only when predicted IoU>=.50; then jointly match all remaining confirmed active/lost tracks at original .30; tentative tracks take remaining high boxes.',
        rationale='Unconditional active-first reduced IDSW/Frag but raised FN. Weak active matches should compete in the original fallback instead of taking precedence.',
        unchanged='Same MOT detector cache, original .10 low floor, .60 high threshold, high/low fallback gates, IoU*score reward, Kalman Q/R, lifecycle. No extra recovery or appearance.',
        controls='With strong_priority=False every previous confirmed-first+score export must be byte-exact. New decision rule never sees GT.',
        selection='The fixed .50 IoU threshold reuses the existing low-stage threshold; chosen before evaluating this variant, not tuned over a grid. Still exploratory after earlier development results.',
        sources={str(f):c.m.study.sha256(f) for f in (Path(__file__),path,HERE/'priority.py',c.m.PROJECT/'tracker.py')})
    file=c.OUT/'strong_active_plan.json'
    if file.exists():assert json.loads(file.read_text())==plan
    else:c.m.study.save_json(file,plan)
    checks={};stats=[];infos=[]
    for scene,info in split.items():
        infos.append(dict(name=scene,frames=info['validation_frames'],fps=info['fps']))
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as data:boxes,offsets=data['boxes'],data['offsets']
        for enabled in (False,True):
            tracker=new.Tracker(buffer=info['fps'],priority=True,score_fusion=True,strong_priority=enabled)
            rows=[]
            for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=tracker.update([new.base.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]])
                assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                for o in obs:
                    x,y,r,bottom=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
            if not enabled:
                stream=io.StringIO(newline='');csv.writer(stream).writerows(rows)
                prior=c.OUT/'MOT17/trackers/confirmed_first_score/data'/(scene+'.txt')
                assert stream.getvalue().encode()==prior.read_bytes();checks[scene]=True
            else:
                target=c.OUT/'MOT17/trackers/strong_active_score/data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
                c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(cache)))
                stats.append(dict(sequence=scene,strong_priority_matches=tracker.strong_priority_matches,frames=info['validation_frames']))
        print(scene,'strong-active replay; disabled path exactly matches prior baseline',flush=True)
    c.m.VARIANTS=('strong_active_score',)
    rows=c.c.evaluation.evaluate(c.OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',infos)
    c.c.write(c.OUT/'strong_active_metrics.csv',rows);c.c.write(c.OUT/'strong_active_counts.csv',stats)
    c.m.study.save_json(c.OUT/'strong_active_checks.json',dict(synthetic_weak_and_strong_priority_controls=True,
        all_7_disabled_exports_exact=checks,same_input_and_GT=True,no_GT_in_tracking=True,unique_outputs=True,
        audited_identity=True,frames=2652,metric_rows=len(rows)))
    print(rows[-1])

if __name__=='__main__':main()

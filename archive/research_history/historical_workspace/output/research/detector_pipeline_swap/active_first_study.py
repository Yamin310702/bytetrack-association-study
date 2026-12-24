"""Single state-priority intervention following the remaining-IDSW audit."""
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
c=load('active_fix_context',HERE/'run.py')
p=load('active_fix_old_priority',HERE/'priority.py')

def main():
    source=(HERE/'priority.py').read_text()
    before='groups=([t for t in self.tracks if t.confirmed],[t for t in self.tracks if not t.confirmed]) if self.priority else (self.tracks,)'
    after='groups=([t for t in self.tracks if t.confirmed and t.last_seen==self.frame-1],[t for t in self.tracks if t.confirmed and t.last_seen<self.frame-1],[t for t in self.tracks if not t.confirmed]) if self.priority else (self.tracks,)'
    assert source.count(before)==1;modified=source.replace(before,after)
    path=HERE/'active_first.py'
    if path.exists():assert path.read_text()==modified
    else:path.write_text(modified)
    (HERE/'active_first_change.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),modified.splitlines(True),fromfile='priority.py',tofile='active_first.py')))
    new=load('active_fix_new_priority',path)
    assert p.controls() and new.controls()
    # Constructed policy check: an active confirmed track reserves a shared box
    # before a geometrically closer, but lost, confirmed track. No correctness claim.
    a=np.array([0.,0.,40.,100.]);b=a+np.array([25.,0.,25.,0.]);d=a+np.array([10.,0.,10.,0.])
    for mod,want in ((p,1),(new,2)):
        t=mod.Tracker(priority=True,score_fusion=True)
        for box in (a,a,b,b):t.update([mod.base.Detection(box.copy(),.9)])
        assert t.update([mod.base.Detection(d.copy(),.9)])[0].track_id==want
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    events=list(csv.DictReader((c.OUT/'remaining_IDSW_events.csv').open()))
    target_events={(r['sequence'],int(r['validation_frame']),int(r['new_track_id'])):r for r in events if r['method']=='confirmed_first_score' and r['pattern']=='active__to__retained_lost'}
    assert len(target_events)==40
    plan=dict(scope='Exploratory single-rule repair after IDSW state audit; same inspected 7 MOT17 half-val windows.',
        intervention='High matching priority: active confirmed, then retained lost confirmed, then tentative. Same IoU*score reward, thresholds, Q/R, lifecycle, low matching and detections.',
        counterfactual='Log whether the previously matched active ID had an eligible high IoU edge to the lost-selected detection; this is a candidate conflict, not proof that priority always helps.',
        controls='Current refined tracker tracing must reproduce every previous export exactly. New tracker receives no GT.',
        sources={str(f):c.m.study.sha256(f) for f in (Path(__file__),HERE/'priority.py',path,c.m.PROJECT/'tracker.py')})
    file=c.OUT/'active_first_plan.json'
    if file.exists():assert json.loads(file.read_text())==plan
    else:c.m.study.save_json(file,plan)
    conflicts=[];checks={};infos=[]
    for scene,info in split.items():
        infos.append(dict(name=scene,frames=info['validation_frames'],fps=info['fps']))
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as saved:boxes,offsets=saved['boxes'],saved['offsets']
        tracker=p.Tracker(buffer=info['fps'],priority=True,score_fusion=True)
        plain=p.assign
        def trace(tracks,dets,predictions,min_iou,min_scores,score_fusion=False):
            pairs=plain(tracks,dets,predictions,min_iou,min_scores,score_fusion)
            if tracks and dets and all(t.confirmed for t in tracks):
                ids={t.id:i for i,t in enumerate(tracks)}
                for row,col in pairs:
                    event=target_events.get((scene,tracker.frame,tracks[row].id))
                    if event is None:continue
                    old=int(event['previous_track_id']);old_index=ids.get(old)
                    old_iou=None
                    if old_index is not None:
                        old_iou=float(p.base.iou_matrix(predictions[old][None],dets[col].xyxy[None])[0,0])
                    conflicts.append(dict(sequence=scene,validation_frame=tracker.frame,original_frame=event['original_frame'],gt_id=event['gt_id'],
                        active_previous_id=old,lost_selected_id=tracks[row].id,
                        active_previous_id_in_high_pool=old_index is not None,
                        active_previous_iou=old_iou,active_had_eligible_edge=old_iou is not None and old_iou>=.30,
                        lost_selected_iou=float(p.base.iou_matrix(predictions[tracks[row].id][None],dets[col].xyxy[None])[0,0]),score=dets[col].score))
            return pairs
        p.assign=trace;oldrows=[]
        for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            for o in tracker.update([p.base.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:b]]):
                x,y,r,bottom=o.detection.xyxy;oldrows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
        p.assign=plain
        buffer=io.StringIO(newline='');csv.writer(buffer).writerows(oldrows)
        assert buffer.getvalue().encode()==(c.OUT/'MOT17/trackers/confirmed_first_score/data'/(scene+'.txt')).read_bytes()
        checks[scene]=True
        tracker=new.Tracker(buffer=info['fps'],priority=True,score_fusion=True);rows=[]
        for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            obs=tracker.update([new.base.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:b]])
            assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
            for o in obs:
                x,y,r,bottom=o.detection.xyxy;rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
        target=c.OUT/'MOT17/trackers/active_first_score/data'/(scene+'.txt');target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
        c.m.study.save_json(target.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(target),cache_sha256=c.m.study.sha256(cache)))
        print(scene,'active-first replay; old refined outputs exact',flush=True)
    assert len(conflicts)==40
    c.c.write(c.OUT/'active_lost_candidate_conflicts.csv',conflicts)
    c.m.VARIANTS=('active_first_score',)
    results=c.c.evaluation.evaluate(c.OUT,'MOT17',c.OUT/'inputs/mot_ablation_pipeline',infos)
    c.c.write(c.OUT/'active_first_metrics.csv',results)
    c.m.study.save_json(c.OUT/'active_first_checks.json',dict(synthetic_state_priority_control=True,all_7_previous_exports_exact=checks,
        target_IDSW_events=40,active_eligible_conflicts=sum(r['active_had_eligible_edge'] for r in conflicts),no_GT_in_decisions=True,audited_identity=True))
    print('Active eligible conflicts',sum(r['active_had_eligible_edge'] for r in conflicts),'of 40')
    print(results[-1])

if __name__=='__main__':main()

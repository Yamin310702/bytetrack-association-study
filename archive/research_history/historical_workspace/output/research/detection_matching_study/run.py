"""Factor score reward, eligibility and assignment objective on fixed detections."""
import csv,difflib,importlib.util,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('detection_matching_order_context',ROOT/'matching_order_study/run.py')
o=importlib.util.module_from_spec(spec);sys.modules[spec.name]=o;spec.loader.exec_module(o)
c=o.c
sys.path.insert(0,str(ROOT/'official_replay/deps'))
import lap
POLICIES=('plain','fused_reward','fused_gate','fused_lap')
CONFIGS={pool+'_'+policy:(pool,policy) for pool in ('joint','priority') for policy in POLICIES}

def matrix_assign(overlaps,scores,policy):
    """High-stage only. Return row/column pairs on a rectangular matrix."""
    if not overlaps.size:return []
    quality=overlaps.copy() if policy=='plain' else np.multiply(overlaps,scores[None,:])
    cost=np.subtract(1.,quality)
    allowed=(overlaps>=.30) if policy in ('plain','fused_reward') else (cost<=.80)
    allowed &= scores[None,:]>=.60
    if policy=='fused_lap':
        bounded=np.where(allowed,cost,10.)
        _,cols,_=lap.lapjv(bounded,extend_cost=True,cost_limit=.80)
        return [(i,int(j)) for i,j in enumerate(cols) if j>=0 and allowed[i,j]]
    # Explicit out avoids the environment's previously diagnosed large-array + issue.
    reward=np.empty_like(quality);np.add(quality,min(overlaps.shape)+1.,out=reward)
    reward[~allowed]=0.
    rows,cols=linear_sum_assignment(reward,maximize=True)
    return [(int(i),int(j)) for i,j in zip(rows,cols,strict=True) if allowed[i,j]]

def make_high(mod,policy):
    def high_assign(tracks,detections,predictions,min_iou,min_scores):
        if not tracks or not detections:return []
        overlap=mod.iou_matrix(np.stack([predictions[t.id] for t in tracks]),np.stack([d.xyxy for d in detections]))
        return matrix_assign(overlap,np.array([d.score for d in detections]),policy)
    return high_assign

anchor='for row, col in assign(group, candidates, predictions, .30, [0.60] * len(group)):'
assert o.source.count(anchor)==1
source=o.source.replace(anchor,anchor.replace('in assign(','in high_assign('))
def create(name,fps):
    pool,policy=CONFIGS[name]
    mod=type(sys)('detection_adapter_'+name);sys.modules[mod.__name__]=mod
    mod.EXPERIMENT_BIRTH_FLOOR=.70;mod.EXPERIMENT_FIRST_FRAME=True
    mod.POOL_POLICY='joint' if pool=='joint' else 'official_order'
    exec(compile(source,str(HERE/'tracker_adapter.py'),'exec'),mod.__dict__)
    mod.high_assign=make_high(mod,policy)
    return mod,mod.Tracker('fixed-010',buffer=fps)

def controls():
    # Fixed eligibility, different reward: a slightly lower IoU/high-confidence box wins.
    ov=np.array([[.8,.7]]);scores=np.array([.61,.99])
    assert matrix_assign(ov,scores,'plain')==[(0,0)]
    assert matrix_assign(ov,scores,'fused_reward')==[(0,1)]
    # Changing eligibility is distinct from changing ranking.
    ov=np.array([[.25]]);scores=np.array([.9])
    assert matrix_assign(ov,scores,'fused_reward')==[]
    assert matrix_assign(ov,scores,'fused_gate')==[(0,0)]
    # Same eligible graph; LAP can prefer fewer good matches over two costly matches.
    ov=np.array([[.99,.21],[.21,0.]]);scores=np.array([1.,1.])
    assert len(matrix_assign(ov,scores,'fused_gate'))==2
    assert matrix_assign(ov,scores,'fused_lap')==[(0,0)]
    assert matrix_assign(np.empty((0,2)),np.ones(2),'plain')==[]
    # Rectangular random matrices: plain reproduces the original objective exactly.
    rng=np.random.default_rng(231)
    for n,m in [(1,8),(9,2),(17,23),(100,130)]:
        ov=rng.random((n,m));sc=rng.uniform(.6,1,m);allowed=ov>=.3
        reward=np.where(allowed,min(n,m)+1+ov,0.)
        r,k=linear_sum_assignment(reward,maximize=True)
        expected=[(int(i),int(j)) for i,j in zip(r,k,strict=True) if allowed[i,j]]
        assert matrix_assign(ov,sc,'plain')==expected
    return dict(score_reward_choice=True,gate_admission=True,objective_cardinality_difference=True,empty_and_rectangular=True)

def main():
    checks=controls();cv2.setNumThreads(2);c.m.verify_frozen_sources();OUT.mkdir(exist_ok=True)
    (HERE/'tracker_adapter.py').write_text(source)
    (HERE/'detection_matching.diff').write_text(''.join(difflib.unified_diff(o.source.splitlines(True),source.splitlines(True),fromfile='matching_order_adapter.py',tofile='detection_matching_adapter.py')))
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());infos=[dict(name=s,frames=r['validation_frames'],fps=r['fps']) for s,r in split.items()]
    work=c.OUT/'inputs/mot_ablation_pipeline'
    plan=dict(configs=CONFIGS,scope='Seven previously inspected MOT17 half-validation windows, 2652 frames; exploratory, no independent validation.',
        fixed='Same archived detector boxes/scores, birth .70, immediate first-frame activation, high score >=.60, low score >=.10, low-stage IoU .50, original cxcywh Kalman, Q/R, retained-track lifecycle, raw-box output.',
        policies={'plain':'quality=IoU, IoU>=.30, cardinality-first Hungarian',
                  'fused_reward':'quality=IoU*score, same IoU>=.30 gate, cardinality-first Hungarian',
                  'fused_gate':'quality=IoU*score, cost=1-quality<=.80 replaces IoU gate, cardinality-first Hungarian',
                  'fused_lap':'Same fused cost and <=.80 eligibility; LAPJV extend_cost=True cost_limit=.80'},
        pool='joint all retained tracks; priority confirmed high then confirmed low then tentative high. Fusion/gate applied to all high-stage groups, including tentative.',
        limitations='Partial mechanism study, not official equivalence. Official tentative cost limit .70 is NOT introduced here; all high groups use .80 for isolation. No low-stage fusion. No appearance, detector training or new inference.',
        source_hashes={str(p):c.m.study.sha256(p) for p in [Path(__file__),ROOT/'matching_order_study/run.py',c.m.PROJECT/'tracker.py',ROOT/'official_replay/vendor/matching.py',c.c.BASE/'identity_safe.py']},lap_version=lap.__version__)
    c.m.study.save_json(OUT/'plan.json',plan)
    exact={};events=[]
    for info in infos:
        scene=info['name'];cache=work/'cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        for name in CONFIGS:
            mod,t=create(name,info['fps']);rows=[];counts={}
            for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=t.update([mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:z]])
                assert len({v.track_id for v in obs})==len(obs) and len({id(v.detection) for v in obs})==len(obs)
                for v in obs:
                    x,y,r,bot=v.detection.xyxy;rows.append([frame,v.track_id,x,y,r-x,bot-y,v.detection.score,-1,-1,-1])
                    counts[v.stage]=counts.get(v.stage,0)+1
            path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(cache)))
            if name.endswith('_plain'):
                refname='joint070_start' if name.startswith('joint') else 'ordered070_start'
                ref=ROOT/'matching_order_study/results/MOT17/trackers'/refname/'data'/(scene+'.txt')
                record=json.loads(ref.with_suffix('.json').read_text())
                assert c.m.study.sha256(ref)==record['prediction_sha256'] and c.m.study.sha256(cache)==record['cache_sha256']
                assert path.read_bytes()==ref.read_bytes(),(scene,name)
                exact[scene+'/'+name]=True
            events.append(dict(sequence=scene,variant=name,**counts))
        print(scene,'eight matching variants completed; both plain controls exact',flush=True)
    c.m.VARIANTS=tuple(n for n in CONFIGS if not n.endswith('_plain'))
    metrics=c.c.evaluation.evaluate(OUT,'MOT17',work,infos)
    old=list(csv.DictReader((ROOT/'matching_order_study/results/metrics.csv').open()))
    for name,ref in [('joint_plain','joint070_start'),('priority_plain','ordered070_start')]:
        metrics.extend(dict(r,variant=name) for r in old if r['variant']==ref)
    assert len(metrics)==64
    c.c.write(OUT/'metrics.csv',metrics);combined=[r for r in metrics if r['sequence']=='COMBINED_SEQ']
    official=next(r for r in csv.DictReader((ROOT/'matching_order_study/results/combined_metrics.csv').open()) if r['variant']=='official_reference')
    c.c.write(OUT/'combined_metrics.csv',combined+[official]);c.c.write(OUT/'stage_counts.csv',events)
    c.m.verify_frozen_sources()
    c.m.study.save_json(OUT/'checks.json',dict(controls=checks,all_14_plain_exports_exact=exact,unique_outputs=True,metric_rows=64,audited_identity=True,original_sources_unchanged=True))
    for r in combined:print(r,flush=True)
if __name__=='__main__':main()

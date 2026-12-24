"""Controlled low-score recovery: preserve the current detector/high-stage baseline."""
import csv,difflib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('lost_recovery_matching_context',ROOT/'detection_matching_study/run.py')
x=importlib.util.module_from_spec(spec);sys.modules[spec.name]=x;spec.loader.exec_module(x)
c=x.c
CONFIGS={'control':(0,'none'),'gap1_iou':(1,'none'),'buffer_iou':('fps','none'),'buffer_Rnorm':('fps','Rnorm'),'buffer_maha':('fps','maha')}
GATE=float(chi2.ppf(.95,2))
old='for row, col in assign(lost, candidates, predictions, .50,'
assert x.source.count(old)==1
source=x.source.replace(old,old.replace('in assign(','in recovery_assign('))

def motion_distance(track,boxes):
    centers=np.multiply(np.add(boxes[:,:2],boxes[:,2:]),.5)
    delta=np.subtract(centers,track.filter.statePre[:2,0])
    h=track.filter.measurementMatrix[:2];r=track.filter.measurementNoiseCov[:2,:2].copy()
    s=np.empty((2,2));np.add(h@track.filter.errorCovPre@h.T,r,out=s)
    s=np.multiply(np.add(s,s.T),.5)
    assert np.linalg.eigvalsh(s).min()>0
    maha=np.einsum('ij,ji->i',delta,np.linalg.solve(s,delta.T))
    rnorm=np.sum(np.square(delta),axis=1)/(np.trace(r)/2)
    return rnorm,maha,s

def create(name,fps):
    gap,gate=CONFIGS[name]
    mod=type(sys)('lost_recovery_adapter_'+name);sys.modules[mod.__name__]=mod
    mod.EXPERIMENT_BIRTH_FLOOR=.70;mod.EXPERIMENT_FIRST_FRAME=True;mod.POOL_POLICY='official_order'
    exec(compile(source,str(HERE/'tracker_adapter.py'),'exec'),mod.__dict__)
    mod.high_assign=x.make_high(mod,'fused_lap');t=mod.Tracker('fixed-010',buffer=fps,low_recovery_gap=fps if gap=='fps' else gap)
    t.recovery_events=[];t.recovery_counts=Counter()
    def recovery_assign(tracks,dets,pred,min_iou,min_scores):
        if not tracks or not dets:return []
        boxes=np.stack([d.xyxy for d in dets]);overlap=mod.iou_matrix(np.stack([pred[q.id] for q in tracks]),boxes)
        eligible=(overlap>=min_iou)&(np.array([d.score for d in dets])[None,:]>=np.asarray(min_scores)[:,None])
        rn=np.empty_like(overlap);ma=np.empty_like(overlap);cov=[]
        for i,track in enumerate(tracks):rn[i],ma[i],s=motion_distance(track,boxes);cov.append(s)
        passed=np.ones_like(eligible) if gate=='none' else ((rn if gate=='Rnorm' else ma)<=GATE)
        allowed=eligible&passed
        reward=np.empty_like(overlap);np.add(overlap,min(overlap.shape)+1.,out=reward);reward[~allowed]=0.
        rr,cc=linear_sum_assignment(reward,maximize=True)
        pairs=[(int(i),int(j)) for i,j in zip(rr,cc,strict=True) if allowed[i,j]]
        t.recovery_counts['calls']+=1;t.recovery_counts['iou_eligible_edges']+=int(eligible.sum());t.recovery_counts['gate_rejected_edges']+=int((eligible&~passed).sum());t.recovery_counts['selected']+=len(pairs)
        for i,j in pairs:
            q,d=tracks[i],dets[j]
            t.recovery_events.append(dict(frame=t.frame,track_id=q.id,missed_frames=t.frame-q.last_seen-1,score=d.score,iou=float(overlap[i,j]),Rnorm_d2=float(rn[i,j]),mahalanobis_d2=float(ma[i,j]),innovation_cov_xx=float(cov[i][0,0]),innovation_cov_yy=float(cov[i][1,1]),gate=gate,gate_threshold=GATE,x1=float(d.xyxy[0]),y1=float(d.xyxy[1]),x2=float(d.xyxy[2]),y2=float(d.xyxy[3])))
        return pairs
    mod.recovery_assign=recovery_assign
    return mod,t

def controls():
    box=np.array([10.,10.,50.,110.])
    for name,(gap,gate) in CONFIGS.items():
        mod,t=create(name,30);D=lambda s:mod.Detection(box.copy(),s)
        assert len(t.update([D(.9)]))==1
        assert not t.update([])
        out=t.update([D(.2)])
        assert bool(out)==(gap!=0),(name,'one gap')
        if out:assert out[0].track_id==1 and out[0].stage=='recovery'
        mod,t=create(name,30);t.update([D(.9)]);t.update([]);t.update([])
        assert bool(t.update([D(.2)]))==(gap=='fps'),(name,'two gap')
        mod,t=create(name,30)
        for _ in range(3):assert not t.update([D(.2)])
        mod,t=create(name,30);t.update([D(.9)]);t.update([])
        for _ in range(31):t.update([])
        assert not t.update([D(.2)]),(name,'expired')
        mod,t=create(name,30);t.update([D(.9)]);t.update([])
        out=t.update([D(.9),D(.2)])
        assert len(out)==1 and out[0].stage=='high'
    mod,t=create('buffer_maha',30);t.update([mod.Detection(box.copy(),.9)]);q=t.tracks[0];q.predict()
    target=np.array([[27.,10.,67.,110.]])
    rn,ma,s=motion_distance(q,target)
    assert rn[0]>GATE and ma[0]<GATE
    residual=np.array([17.,0.]);assert np.isclose(ma[0],residual@np.linalg.solve(s,residual))
    before=s.copy();q.predict();_,_,after=motion_distance(q,target)
    assert np.trace(after)>np.trace(before)
    return dict(gap_and_expiry=True,no_low_births=True,high_stage_priority=True,uncertainty_vs_R_control=True,analytic_mahalanobis=True,covariance_grows_when_unobserved=True)

def main():
    checks=controls();cv2.setNumThreads(2);c.m.verify_frozen_sources();OUT.mkdir(exist_ok=True)
    (HERE/'tracker_adapter.py').write_text(source)
    (HERE/'recovery.diff').write_text(''.join(difflib.unified_diff(x.source.splitlines(True),source.splitlines(True),fromfile='current_matching_adapter.py',tofile='lost_recovery_adapter.py')))
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());infos=[dict(name=s,frames=r['validation_frames'],fps=r['fps']) for s,r in split.items()];work=c.OUT/'inputs/mot_ablation_pipeline'
    c.m.study.save_json(OUT/'plan.json',dict(configs=CONFIGS,scope='Same seven inspected MOT17 half-validation windows, 2652 frames; exploratory, no independent validation.',
       fixed='Current priority_fused_lap high-stage code, score .60, fused cost limit .80; birth .70, immediate first-frame activation; active low stage score .10 / IoU .50; original cxcywh Kalman Q/R; raw boxes and retention unchanged.',
       intervention='Only a separate leftover-low association to confirmed lost tracks not consumed by earlier stages. gap=frame-last_seen-1. gap1 permits one missed frame; buffer permits up to source FPS missed frames (same lifecycle buffer). Active low keeps first use.',
       gates='Recovery IoU>=.50 for all treatments, original cardinality-first IoU assignment. buffer_Rnorm adds center squared distance / mean diagonal R <= chi2(.95,2). buffer_maha adds residual^T (H P_pre H^T+R)^-1 residual <= same 5.9915. Both are hard extra gates, not a motion-only replacement or widening IoU gate.',
       caution='Nominal chi-square cutoff does not prove calibrated uncertainty. Full-buffer recovery may match wrong people. No score/birth sweep and no appearance features.',
       sources={str(p):c.m.study.sha256(p) for p in [Path(__file__),ROOT/'detection_matching_study/run.py',c.m.PROJECT/'tracker.py',c.c.BASE/'identity_safe.py']}))
    exact={};events=[];counters=[]
    for info in infos:
        scene=info['name'];cache=work/'cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        ref=x.OUT/'MOT17/trackers/priority_fused_lap/data'/(scene+'.txt');record=json.loads(ref.with_suffix('.json').read_text());assert c.m.study.sha256(ref)==record['prediction_sha256'] and c.m.study.sha256(cache)==record['cache_sha256']
        for name in CONFIGS:
            mod,t=create(name,info['fps']);rows=[]
            for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=t.update([mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:b]])
                assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
                for q in obs:
                    l,top,r,bot=q.detection.xyxy;rows.append([frame,q.track_id,l,top,r-l,bot-top,q.detection.score,-1,-1,-1])
            path=OUT/'MOT17/trackers'/name/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            c.m.study.save_json(path.with_suffix('.json'),dict(prediction_sha256=c.m.study.sha256(path),cache_sha256=c.m.study.sha256(cache)))
            if name=='control':assert path.read_bytes()==ref.read_bytes();exact[scene]=True
            events.extend(dict(sequence=scene,variant=name,**e) for e in t.recovery_events);counters.append(dict(sequence=scene,variant=name,**t.recovery_counts))
        print(scene,'five variants completed; control byte-exact',flush=True)
    c.m.VARIANTS=tuple(CONFIGS)
    rows=c.c.evaluation.evaluate(OUT,'MOT17',work,infos)
    c.c.write(OUT/'metrics.csv',rows);c.c.write(OUT/'combined_metrics.csv',[r for r in rows if r['sequence']=='COMBINED_SEQ']);c.c.write(OUT/'recovery_associations.csv',events);c.c.write(OUT/'recovery_counters.csv',counters)
    c.m.verify_frozen_sources();c.m.study.save_json(OUT/'checks.json',dict(controls=checks,unchanged_control_byte_exact=exact,metric_rows=len(rows),audited_identity=True,original_sources_unchanged=True,unique_outputs=True))
    for r in rows:
        if r['sequence']=='COMBINED_SEQ':print(r,flush=True)
if __name__=='__main__':main()

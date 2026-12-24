"""Broader lost-pair graph; same neural architecture and past-only feature definition."""
import inspect,sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'neural_recovery_study'));import runtime as n
c=n.c
# Only candidate eligibility/context changes in the existing causal feature function.
_source=inspect.getsource(n.features).replace('def features(', 'def features030(').replace('ov>=.50','ov>=.30').replace('IoU>=.50','IoU>=.30')
_ns=dict(n.__dict__);exec(compile(_source,str(HERE/'features030_adapter.py'),'exec'),_ns);features030=_ns['features030']
THRESHOLDS=(.3,.4,.5,.6,.7,.8,.9,.95)
def choose(scores,y):
    rows=[]
    for t in THRESHOLDS:
        keep=scores>=t;tp=int(np.sum(keep&(y==1)));fp=int(np.sum(keep&(y==0)));fn=int(np.sum(~keep&(y==1)));f=1.25*tp/(1.25*tp+.25*fn+fp) if tp else 0.
        rows.append(dict(threshold=t,TP=tp,FP=fp,FN=fn,F05=f))
    return max(rows,key=lambda q:(q['F05'],q['threshold']))['threshold'],rows

def create(fps,kind,model=None,scaler=None,threshold=.3):
    if kind=='none':return n.learned_tracker(fps,'none')
    if kind=='mlp050_replay':return n.learned_tracker(fps,'mlp',model,scaler,threshold)
    mod,t=n.create_base('recovery',fps);t.audit_events=[];t.audit_counts=Counter()
    def recover(tracks,dets,pred,min_iou,min_scores):
        pairs,b,h,ll,ov=features030(tracks,dets,pred,t.frame,fps)
        if not pairs:return []
        if kind.startswith('iou030'):score=np.array([ov[i,j] for i,j in pairs])
        else:
            with torch.inference_mode():score=torch.sigmoid(model(*n.transform(b,h,ll,scaler))).numpy().copy()
        if kind=='iou030_cardinal':
            allowed=ov>=.30;reward=np.empty_like(ov);np.add(ov,min(ov.shape)+1.,out=reward);reward[~allowed]=0.;rr,cc=linear_sum_assignment(reward,maximize=True)
            selected=[(int(i),int(j)) for i,j in zip(rr,cc,strict=True) if allowed[i,j]]
        else:
            cost=np.full(ov.shape,10.)
            for (i,j),s in zip(pairs,score,strict=True):
                if s>=threshold:cost[i,j]=1-float(s)
            _,cols,_=n.r.x.lap.lapjv(cost,extend_cost=True,cost_limit=1-threshold);selected=[(i,int(j)) for i,j in enumerate(cols) if j>=0 and cost[i,j]<10.]
        t.audit_counts['candidate_pairs']+=len(pairs);t.audit_counts['selected']+=len(selected);t.audit_counts['score_rejected']+=int(np.sum(score<threshold)) if kind!='iou030_cardinal' else 0
        smap={p:float(s) for p,s in zip(pairs,score,strict=True)}
        for i,j in selected:t.audit_events.append(dict(frame=t.frame,track_id=tracks[i].id,association_score=smap[i,j],detector_score=dets[j].score,IoU=float(ov[i,j]),gap=t.frame-tracks[i].last_seen-1))
        return selected
    mod.recovery_assign=recover
    return mod,t

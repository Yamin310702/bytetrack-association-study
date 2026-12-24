import numpy as np,torch
from features_five import vector,cv5

def centres(tracker,frame,fps,kind,model=None,alpha_KF=.5):
    if kind=='KF' or (kind=='BLEND' and alpha_KF==1):return {},dict(eligible=0,clipped_features=0,feature_count=0,mean_shift_vs_KF=0.)
    tracks=[t for t in tracker.tracks if t.confirmed and len(t.history)>=5 and 1<=frame-t.last_seen<=8]
    if not tracks:return {},dict(eligible=0,clipped_features=0,feature_count=0,mean_shift_vs_KF=0.)
    entries=[vector(t.history,frame,fps) for t in tracks];x=np.stack([e[0] for e in entries]);clipped=0
    if kind=='CV5':pred=np.array([cv5(v) for v in x])
    else:
        with torch.no_grad():
            xx=torch.from_numpy(x);clipped=int((((xx-model.mean)/model.std).abs()>10).sum());pred=model(xx).cpu().numpy()
    result={};shifts=[]
    for t,entry,p in zip(tracks,entries,pred):
        _,last,wh=entry;nn=last+wh*p;kf=(t.filter.F@t.filter.x)[:2];centre=alpha_KF*kf+(1-alpha_KF)*nn if kind=='BLEND' else nn;assert np.isfinite(centre).all()
        if np.any(centre!=kf):result[t.id]=centre
        shifts.append(float(np.linalg.norm(centre-kf)))
    return result,dict(eligible=len(tracks),clipped_features=clipped,feature_count=len(tracks)*16,mean_shift_vs_KF=float(np.mean(shifts)))

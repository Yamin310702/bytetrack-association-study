"""Candidate-independent, past-only motion inputs and bounded matching correction."""
import numpy as np
from kalman import measurement
HISTORY=5
LIMITS=np.array([1.,1.,np.log(2.),np.log(2.)],np.float32)
BASE_NAMES=['KF_dx_over_last_width','KF_dy_over_last_height','log_KF_width_ratio','log_KF_height_ratio',
    'vx_over_last_width','vy_over_last_height','gap_over_fps','sigma_x_over_width','sigma_y_over_height',
    'sigma_width_over_width','sigma_height_over_height','last_score','history_fraction']
HIST_NAMES=['past_dx_over_last_width','past_dy_over_last_height','log_width_ratio','log_height_ratio','score','age_over_fps']


def features(tracks,frame,fps):
    base=[];history=[];lengths=[];refs=[]
    for t in tracks:
        z=measurement(t.box);w,h=z[2:];x=t.filter.x;P=t.filter.P
        assert w>0 and h>0 and t.history and all(f<frame for f,b,s in t.history)
        base.append([(x[0]-z[0])/w,(x[1]-z[1])/h,np.log(max(x[2],1.)/w),np.log(max(x[3],1.)/h),
            x[4]/w,x[5]/h,(frame-t.last_seen-1)/fps,np.sqrt(max(P[0,0],0))/w,np.sqrt(max(P[1,1],0))/h,
            np.sqrt(max(P[2,2],0))/w,np.sqrt(max(P[3,3],0))/h,t.history[-1][2],len(t.history)/HISTORY])
        arr=np.zeros((HISTORY,6),np.float32)
        for k,(f,b,score) in enumerate(t.history):
            p=measurement(b);arr[k]=[(p[0]-z[0])/w,(p[1]-z[1])/h,np.log(p[2]/w),np.log(p[3]/h),score,(frame-f)/fps]
        history.append(arr);lengths.append(len(t.history))
        refs.append(np.array([x[0]-w/2,x[1]-h/2,x[0]+w/2,x[1]+h/2]))
    return np.array(base,np.float32),np.array(history,np.float32),np.array(lengths,np.int64),np.array(refs,float)


def target(reference,truth):
    r=measurement(reference);g=measurement(truth)
    return np.array([(g[0]-r[0])/r[2],(g[1]-r[1])/r[3],np.log(g[2]/r[2]),np.log(g[3]/r[3])],np.float32)


def apply_correction(reference,lastbox,delta,gain):
    b=np.asarray(reference,float);d=np.asarray(delta,float)
    if gain==0 or not d.any():return b.copy()  # exact F1 identity, no rounding reconstruction
    if d.shape!=(4,) or not np.isfinite(d).all() or np.any(np.abs(d)>LIMITS+1e-6):raise ValueError('Out-of-bound correction')
    last=measurement(lastbox);r=measurement(b)
    c=r[:2]+gain*d[:2]*last[2:];s=last[2:]*np.exp(gain*d[2:])
    return np.r_[c-s/2,c+s/2]

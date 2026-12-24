"""Current/past-only features. No GT, labels, future frames or image IDs."""
import numpy as np
from kalman import measurement
HISTORY=5
BASE_NAMES=['IoU','dx_over_match_height','dy_over_match_height','log_width_ratio','log_height_ratio',
    'detection_score','gap_over_fps','log1p_NIS4','sigma_x_over_height','sigma_y_over_height',
    'vx_over_height','vy_over_height','last_observed_score','log_KF_width_over_last_width',
    'log_KF_height_over_last_height','high_stage']
HISTORY_NAMES=['past_dx_to_candidate_over_height','past_dy_to_candidate_over_height',
    'past_log_width_ratio','past_log_height_ratio','past_score','past_age_over_fps']


def pair_features(tracks,indices,detections,predictions,frame,fps,stage,pairs,overlap):
    base=[];history=[];lengths=[]
    for i,j in pairs:
        t=tracks[i];d=detections[indices[j]];pb=predictions[t.id]
        w,h=np.maximum(pb[2:]-pb[:2],1.)
        z=measurement(d[:4]);center=(pb[:2]+pb[2:])/2;dw,dh=np.maximum(z[2:],1.)
        residual=z-t.filter.x[:4];S=t.filter.P[:4,:4]+t.filter.R
        nis=max(0.,float(residual@np.linalg.solve(S,residual)))
        lw,lh=np.maximum(t.box[2:]-t.box[:2],1.)
        assert t.history and all(f<frame for f,b,s in t.history),'Future/current observation in history'
        base.append([overlap[i,j],(z[0]-center[0])/h,(z[1]-center[1])/h,np.log(dw/w),np.log(dh/h),
            d[4],(frame-t.last_seen-1)/fps,np.log1p(nis),np.sqrt(max(S[0,0],0))/h,
            np.sqrt(max(S[1,1],0))/h,t.filter.x[4]/h,t.filter.x[5]/h,t.history[-1][2],
            np.log(max(t.filter.x[2],1.)/lw),np.log(max(t.filter.x[3],1.)/lh),float(stage=='high')])
        arr=np.zeros((HISTORY,6),np.float32);past=t.history[-HISTORY:]
        for k,(f,b,score) in enumerate(past):
            c=(b[:2]+b[2:])/2;ww,hh=np.maximum(b[2:]-b[:2],1.)
            arr[k]=[(c[0]-z[0])/h,(c[1]-z[1])/h,np.log(ww/dw),np.log(hh/dh),score,(frame-f)/fps]
        history.append(arr);lengths.append(len(past))
    return np.array(base,np.float32).reshape(-1,16),np.array(history,np.float32).reshape(-1,HISTORY,6),np.array(lengths,np.int64)

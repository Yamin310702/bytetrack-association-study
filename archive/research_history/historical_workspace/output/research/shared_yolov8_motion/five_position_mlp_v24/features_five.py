"""No KF/GT input: five observed centres, known observation times, query horizon."""
import numpy as np

def vector(history,frame,fps):
    last=history[-5:];assert len(last)==5;times=np.array([h[0] for h in last],float);boxes=np.array([h[1] for h in last],float);assert (np.diff(times)>0).all() and frame>times[-1]
    centres=(boxes[:,:2]+boxes[:,2:])/2;wh=boxes[-1,2:]-boxes[-1,:2];assert (wh>0).all();q=(centres-centres[-1])/wh;tt=(times-times[-1])/fps;horizon=(frame-times[-1])/fps;x=np.r_[q.reshape(-1),tt,horizon];assert x.shape==(16,) and np.isfinite(x).all();return x.astype(np.float32),centres[-1],wh

def cv5(x):
    q=np.asarray(x[:10],float).reshape(5,2);t=np.asarray(x[10:15],float);h=float(x[15]);tc=t-t.mean();den=float(tc@tc);assert den>0;slope=(tc[:,None]*(q-q.mean(0))).sum(0)/den;return q.mean(0)-slope*t.mean()+slope*h

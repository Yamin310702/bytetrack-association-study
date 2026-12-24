"""Explicit-output array arithmetic avoids observed NumPy temporary elision."""
import numpy as np

def iou(a,b,xywh=False):
    a=np.array(a,dtype=float,copy=True).reshape(-1,4);b=np.array(b,dtype=float,copy=True).reshape(-1,4)
    if xywh:a[:,2:]+=a[:,:2];b[:,2:]+=b[:,:2]
    shape=(len(a),len(b),2)
    hi=np.minimum(a[:,None,2:],b[None,:,2:],out=np.empty(shape));lo=np.maximum(a[:,None,:2],b[None,:,:2],out=np.empty(shape))
    wh=np.subtract(hi,lo,out=np.empty(shape));np.maximum(wh,0,out=wh);inter=wh.prod(-1)
    aa=np.maximum(a[:,2:]-a[:,:2],0).prod(-1);bb=np.maximum(b[:,2:]-b[:,:2],0).prod(-1)
    union=np.add(aa[:,None],bb[None,:],out=np.empty((len(a),len(b))));np.subtract(union,inter,out=union)
    return np.divide(inter,union,out=np.zeros_like(union),where=union>0)

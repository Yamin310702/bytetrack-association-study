"""Conservative operational GT-IoU labels; never called by tracking decision code."""
import numpy as np

def owner(box,rows):
 if not len(rows):return None
 a=np.asarray(box,float);b=rows[:,2:6].copy();b[:,2:]+=b[:,:2];wh=np.maximum(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]),0);inter=wh.prod(1);area=max(float(np.maximum(a[2:]-a[:2],0).prod()),1e-12);other=np.maximum(b[:,2:]-b[:,:2],0).prod(1);ov=np.divide(inter,area+other-inter,out=np.zeros_like(inter),where=area+other-inter>0);valid=(rows[:,6]!=0)&(rows[:,7]==1);good=np.flatnonzero((ov>=.5)&valid)
 if len(good)!=1 or ((ov>=.5)&~valid).any():return None
 k=int(good[0]);centres=(b[:,:2]+b[:,2:])/2;inside=((centres>a[:2])&(centres<a[2:])).all(1);mixed=valid&inside&(inter/area>=.20);mixed[k]=False
 if mixed.any():return None
 return int(rows[k,1])

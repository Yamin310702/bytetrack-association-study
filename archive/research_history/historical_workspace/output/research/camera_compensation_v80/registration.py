"""GT-free, causal adjacent-frame background registration. No tracker or GT inputs."""
import numpy as np,cv2
def foreground_mask(shape,boxes,scale):
 h,w=shape;mask=np.full((h,w),255,np.uint8);pad=10*scale
 for box in boxes:
  if box[4]<.1:continue
  x,y,x2,y2=box[:4]*scale;cv2.rectangle(mask,(max(int(x-pad),0),max(int(y-pad),0)),(min(int(x2+pad),w-1),min(int(y2+pad),h-1)),0,-1)
 return mask
def prepare(image,boxes):
 h,w=image.shape[:2];scale=min(960/w,1.);size=(round(w*scale),round(h*scale));gray=cv2.cvtColor(cv2.resize(image,size),cv2.COLOR_BGR2GRAY);return gray,foreground_mask(gray.shape,boxes,scale),scale
def estimate(previous,current):
 a,mask0,scale=previous;z,mask1,scale1=current;assert a.shape==z.shape and scale==scale1;p=cv2.goodFeaturesToTrack(a,maxCorners=1000,qualityLevel=.01,minDistance=8,mask=mask0,blockSize=7)
 if p is None:return dict(valid=False,reason='no_features',tracked=0,inliers=0,inlier_fraction=0.,dx=0.,dy=0.)
 q,status,_=cv2.calcOpticalFlowPyrLK(a,z,p,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));back,st2,_=cv2.calcOpticalFlowPyrLK(z,a,q,None,winSize=(21,21),maxLevel=3);p0=p[:,0];p1=q[:,0];h,w=z.shape;inside=(p1[:,0]>=0)&(p1[:,0]<w)&(p1[:,1]>=0)&(p1[:,1]<h);keep=status[:,0].astype(bool)&st2[:,0].astype(bool)&(np.linalg.norm(back[:,0]-p0,axis=1)<1.)&inside;ix=np.flatnonzero(keep);keep[ix]&=mask1[p1[ix,1].astype(int),p1[ix,0].astype(int)]>0;p0,p1=p0[keep],p1[keep]
 if len(p0)<30:return dict(valid=False,reason='few_tracks',tracked=len(p0),inliers=0,inlier_fraction=0.,dx=0.,dy=0.)
 cv2.setRNGSeed(0);A,ins=cv2.estimateAffinePartial2D(p0,p1,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=2000,confidence=.99,refineIters=10)
 if A is None:return dict(valid=False,reason='no_fit',tracked=len(p0),inliers=0,inlier_fraction=0.,dx=0.,dy=0.)
 ins=ins[:,0].astype(bool);n=int(ins.sum())
 if n<30:return dict(valid=False,reason='few_inliers',tracked=len(p0),inliers=n,inlier_fraction=float(ins.mean()),dx=0.,dy=0.)
 delta=np.median(p1[ins]-p0[ins],axis=0)/scale;size=float(np.hypot(A[0,0],A[1,0]));rotation=float(np.degrees(np.arctan2(A[1,0],A[0,0])));valid=.97<=size<=1.03 and abs(rotation)<=3. and np.linalg.norm(delta)<=.08*np.hypot(w,h)/scale
 return dict(valid=bool(valid),reason='ok' if valid else 'quality_geometry',tracked=len(p0),inliers=n,inlier_fraction=float(ins.mean()),dx=float(delta[0]),dy=float(delta[1]),scale=size,rotation_degrees=rotation)
def accepted_delta(row,quality):return np.array([row['dx'],row['dy']],float) if row['valid'] and row['inlier_fraction']>=quality else np.zeros(2)

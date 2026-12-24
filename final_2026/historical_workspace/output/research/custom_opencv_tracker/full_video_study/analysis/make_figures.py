from pathlib import Path
import csv,json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
with (HERE/"coverage.csv").open() as stream:
 coverage=list(csv.DictReader(stream))
groups=("<30%","30-70%",">=70%")
fig,axes=plt.subplots(1,2,figsize=(12.0,4.7),layout="constrained")
colors=("#9ba8a5","#087168","#c39130")
for offset,variant,label,color in zip((-.24,0,.24),("detector_0.10","fixed-010","adaptive"),
                                     ("Raw detector, score >=0.10","Fixed 0.10 tracker","Adaptive tracker"),colors):
 values=[float(next(r["recall_pct"] for r in coverage if r["variant"]==variant and r["visibility"]==g)) for g in groups]
 bars=axes[0].bar(np.arange(3)+offset,values,width=.23,label=label,color=color)
 axes[0].bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
axes[0].set(xticks=np.arange(3),xticklabels=groups,ylabel="Matched GT boxes (%)",ylim=(0,86),xlabel="Ground-truth visibility")
axes[0].set_title("Detector and tracker lose most heavily occluded people",fontsize=11,fontweight="bold")
axes[0].legend(fontsize=8,loc="upper left")
bars=axes[1].barh(("No raw box overlaps GT\nat IoU >=0.50","Only low-score candidates\nare available","A high-score candidate\nis available"),(10611,3249,568),color=("#596b66","#9b72b2","#d8a142"))
axes[1].bar_label(bars,padding=4,fontsize=10)
axes[1].invert_yaxis()
axes[1].set(xlim=(0,12600),xlabel="Missed GT boxes in Fixed 0.10")
axes[1].set_title("Where the 14,428 missed boxes occur",fontsize=11,fontweight="bold")
for ax in axes:
 ax.spines[["top","right"]].set_visible(False)
 ax.grid(axis="y" if ax==axes[0] else "x",alpha=.15)
 ax.set_axisbelow(True)
fig.suptitle("MOT17-02, 600 frames | Custom OpenCV tracker + YOLOX-S",fontsize=13,fontweight="bold")
fig.savefig(HERE/"detector_and_tracker_diagnosis.png",dpi=180)
plt.close(fig)

with (HERE/"tracking_output_labels.csv").open() as stream:
 labels=list(csv.DictReader(stream))
with np.load(STUDY/"detections.npz") as d:
 boxes,offsets=d["boxes"],d["offsets"]
gt=np.loadtxt(STUDY/"gt/MOT17-02-FRCNN/gt/gt.txt",delimiter=",")
data={mode:np.loadtxt(STUDY/"trackers"/mode/"data/MOT17-02-FRCNN.txt",delimiter=",") for mode in ("fixed-010","fixed-015","adaptive")}
def rect_gt(frame,person):
 r=gt[(gt[:,0]==frame)&(gt[:,1]==person)][0]
 return np.r_[r[2:4],r[2:4]+r[4:6]]/2
def rect_pred(mode,frame,track):
 r=data[mode];r=r[(r[:,0]==frame)&(r[:,1]==track)]
 return (np.r_[r[0,2:4],r[0,2:4]+r[0,4:6]]/2) if len(r) else None
def get_track(mode,frame,person):
 match=[r for r in labels if r["mode"]==mode and int(r["frame"])==frame and r["gt_id"]==str(person) and r["outcome"]=="TP"]
 return int(match[0]["track_id"]) if match else None
def panel(frame,mode,roi,person=None,track=None):
 cap=cv2.VideoCapture("/Users/yaminmyataung/Downloads/MOT17-02-DPM-raw.mp4")
 cap.set(cv2.CAP_PROP_POS_FRAMES,frame-1);ok,im=cap.read();cap.release();assert ok
 if person is not None:
  box=rect_gt(frame,person).astype(int)
  cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),(60,205,255),2)
  cv2.putText(im,f"G{person}",tuple(box[:2]+[0,-6]),cv2.FONT_HERSHEY_SIMPLEX,.6,(60,205,255),2)
  track=get_track(mode,frame,person)
 if track is not None:
  b=rect_pred(mode,frame,track)
  if b is not None:
   b=b.astype(int);cv2.rectangle(im,tuple(b[:2]),tuple(b[2:]),(100,255,160),2)
   cv2.putText(im,f"T{track}",tuple(b[:2]+[0,15]),cv2.FONT_HERSHEY_SIMPLEX,.6,(100,255,160),2)
 x0,y0,x1,y1=roi
 crop=cv2.resize(im[y0:y1,x0:x1],(640,420))
 canvas=np.full((470,640,3),(35,50,43),np.uint8)
 canvas[50:]=crop
 cv2.putText(canvas,f"{mode} | original frame {frame}",(15,32),cv2.FONT_HERSHEY_SIMPLEX,.7,(230,255,240),2)
 return canvas
b=rect_gt(145,17)
cx,cy=(b[:2]+b[2:])/2
x0=int(np.clip(cx-130,0,700));y0=int(np.clip(cy-85,0,370));roi=(x0,y0,x0+260,y0+170)
a=panel(145,"fixed-010",roi,person=17)
b=panel(145,"adaptive",roi,person=17)
c=rect_pred("adaptive",461,42)
cx,cy=(c[:2]+c[2:])/2
x0=int(np.clip(cx-130,0,700));y0=int(np.clip(cy-85,0,370));roi=(x0,y0,x0+260,y0+170)
c=panel(461,"fixed-015",roi,track=42)
d=panel(461,"adaptive",roi,track=42)
cv2.imwrite(str(HERE/"two_checked_examples.jpg"),np.vstack((np.hstack((a,b)),np.hstack((c,d)))))

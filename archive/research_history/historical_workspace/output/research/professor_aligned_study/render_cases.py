"""Render original-frame evidence with position-gating circles and ellipses."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,Rectangle,Circle

spec=importlib.util.spec_from_file_location("professor_case_context",HERE/"run_study.py")
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)


def main():
    cases=json.loads((c.OUT/"illustrative_cases.json").read_text())
    infos={(b,i["name"]):(root,i) for b,root,items in c.m.datasets() for i in items}
    output=c.OUT/"case_figures";output.mkdir(exist_ok=True)
    for name,row in cases.items():
        root,info=infos[row["benchmark"],row["sequence"]]
        frame=int(row["frame"])
        image=cv2.imread(str(Path(info["image_dir"])/f'{frame:06}{info["extension"]}'))
        if image is None:raise ValueError((name,frame))
        cx,cy=float(row["prediction_cx"]),float(row["prediction_cy"])
        sigma=float(row["measurement_sigma"]);gate=float(row["gate_threshold"])
        box=np.array([float(row[k]) for k in ("detection_x1","detection_y1","detection_x2","detection_y2")])
        s=np.array([[float(row["covariance_xx"]),float(row["covariance_xy"])],[float(row["covariance_xy"]),float(row["covariance_yy"])]])
        vals,vecs=np.linalg.eigh(s)
        margin=max(float(row["predicted_height"])*.65,np.sqrt(gate*vals.max())*1.2)
        x1=max(0,int(min(cx-margin,box[0]-margin*.3)));x2=min(image.shape[1],int(max(cx+margin,box[2]+margin*.3)))
        y1=max(0,int(min(cy-margin,box[1]-margin*.2)));y2=min(image.shape[0],int(max(cy+margin,box[3]+margin*.2)))
        fig,ax=plt.subplots(figsize=(8,7))
        ax.imshow(cv2.cvtColor(image[y1:y2,x1:x2],cv2.COLOR_BGR2RGB),extent=(x1,x2,y2,y1))
        ax.add_patch(Circle((cx,cy),np.sqrt(gate)*sigma,fill=False,color="#e6b13d",lw=2.5,linestyle="--",label="Euclidean gate (R only)"))
        angle=np.degrees(np.arctan2(vecs[1,1],vecs[0,1]))
        ax.add_patch(Ellipse((cx,cy),2*np.sqrt(gate*vals[1]),2*np.sqrt(gate*vals[0]),angle=angle,
                             fill=False,color="#1ce2cc",lw=2.5,label="Mahalanobis gate (P + R)"))
        ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,color="#ff7c96",lw=2,label="Low-score detection"))
        ax.scatter([cx],[cy],marker="+",s=130,c="white",linewidths=2,label="Predicted center")
        center=(box[:2]+box[2:])*.5
        ax.scatter([center[0]],[center[1]],marker="x",s=80,c="#ff7c96",linewidths=2,label="Detected center")
        if row.get("gt_id") is not None:
            gt=np.loadtxt(root/"gt"/info["name"]/"gt/gt.txt",delimiter=",",ndmin=2)
            selected=gt[(gt[:,0]==frame)&(gt[:,1]==int(row["gt_id"]))]
            if len(selected):
                r=selected[0]
                ax.add_patch(Rectangle((r[2],r[3]),r[4],r[5],fill=False,color="white",lw=1.5,linestyle=":",label=f"GT person {int(row['gt_id'])}"))
        title=f"{row['sequence']} | frame {frame} | track {row['track_id']}"
        ax.set_title(title+"\n"+row["outcome"].replace("_"," "),fontsize=12)
        ax.set(xlim=(x1,x2),ylim=(y2,y1),xlabel="Original image x (pixels)",ylabel="Original image y (pixels)")
        ax.legend(loc="upper left",fontsize=8,framealpha=.85)
        fig.text(.5,.035,f"score={float(row['score']):.3f} | IoU={float(row['iou']):.3f} | threshold={gate:.3f}\n"
            f"Euclidean d²={float(row['euclidean_d2']):.3f} | Mahalanobis d²={float(row['mahalanobis_d2']):.3f}",ha="center",fontsize=10)
        fig.subplots_adjust(bottom=.17,top=.89,left=.12,right=.97)
        fig.savefig(output/(name+".png"),dpi=150);plt.close(fig)
    print("Saved",len(cases),"case figures. Selected for illustration, not representative estimates.")


if __name__=="__main__":main()

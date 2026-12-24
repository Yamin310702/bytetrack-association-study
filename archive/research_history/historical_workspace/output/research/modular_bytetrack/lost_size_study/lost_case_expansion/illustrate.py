"""First chronological labelable same/wrong F1 episode, chosen without model scores."""
import json
from pathlib import Path
import cv2
import numpy as np
import common as a


def main():
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());eps=a.read(a.OUT/'all_lost_episodes.csv');chosen=[]
 for outcome in ['same_GT','different_GT']:
  episode=next(q for q in eps if q['identity_outcome']==outcome and q['source_status']=='labelable_source');scene=episode['sequence'];tid=int(episode['track_id']);gid=int(episode['source_gt']);new=int(episode['recovered_gt']);frames=[int(episode[k]) for k in ['last_seen','start_frame','end_frame']]
  gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);pred=np.loadtxt(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt'),delimiter=',',ndmin=2)
  scope=gt[np.isin(gt[:,0],frames)&np.isin(gt[:,1],[gid,new])];coords=scope[:,2:6].copy();coords[:,2:]+=coords[:,:2]
  lower=np.maximum(coords[:,:2].min(0)-80,0).astype(int);upper=(coords[:,2:].max(0)+80).astype(int);panels=[]
  for f in frames:
   original=split[scene]['first_original_frame']+f-1;image=cv2.imread(str(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{original:06d}.jpg'));assert image is not None
   for ident in sorted({gid,new}):
    g=gt[(gt[:,0]==f)&(gt[:,1]==ident)]
    if len(g):
     b=np.r_[g[0,2:4],g[0,2:4]+g[0,4:6]].astype(int);color=(50,200,60) if ident==gid else (40,70,230);cv2.rectangle(image,tuple(b[:2]),tuple(b[2:]),color,3);cv2.putText(image,f'GT {ident}',tuple(b[:2]-[0,5]),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
   output=pred[(pred[:,0]==f)&(pred[:,1]==tid)]
   if len(output):
    b=np.r_[output[0,2:4],output[0,2:4]+output[0,4:6]].astype(int);cv2.rectangle(image,tuple(b[:2]),tuple(b[2:]),(230,145,30),2)
   crop=image[lower[1]:min(upper[1],image.shape[0]),lower[0]:min(upper[0],image.shape[1])];h,w=crop.shape[:2];ratio=min(440/w,340/h);resized=cv2.resize(crop,(round(w*ratio),round(h*ratio)))
   panel=np.full((425,460,3),248,np.uint8);y=80+(340-resized.shape[0])//2;x=(460-resized.shape[1])//2;panel[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
   lines=[scene+f' / original {original}',f'Track T{tid}: '+('output matched' if len(output) else 'LOST / no output'),f'GT {gid} -> GT {new}' if f==frames[-1] else f'Source owner: GT {gid}']
   for i,line in enumerate(lines):cv2.putText(panel,line,(12,23+i*23),cv2.FONT_HERSHEY_SIMPLEX,.50,(35,55,65),1,cv2.LINE_AA)
   panels.append(panel)
  name='lost_case_'+outcome+'.jpg';cv2.imwrite(str(a.OUT/name),np.hstack(panels));chosen.append(dict(**episode,image=name,original_frames=[split[scene]['first_original_frame']+f-1 for f in frames]))
 a.save(a.OUT/'illustrative_episodes.json',chosen)
 print(json.dumps(chosen,indent=2))


if __name__=='__main__':main()

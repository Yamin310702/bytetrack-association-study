from pathlib import Path
import json,csv
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';DATA=Path.home()/'Downloads/MOT17/train'
def read(p):return list(csv.DictReader(p.open()))
def rect(box,origin,color,label,image):
    x,y,x2,y2=np.rint(np.asarray(box)-np.tile(origin,2)).astype(int);cv2.rectangle(image,(x,y),(x2,y2),color,2);
    if label:cv2.putText(image,label,(max(1,x),max(14,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
def main():
    plan=json.loads((OUT/'plan.json').read_text());summary=read(OUT/'case_summary.csv');clips=[];cv2.setNumThreads(1)
    for c in plan['cases']:
        phase=c['phase'];scene=c['scene'];gt=np.loadtxt(DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);info=plan['layout']['splits'][phase][scene];matches=read(OUT/'tracking'/phase/'CLEAR_matches.csv');root=OUT/'cases'/c['case'];root.mkdir(parents=True,exist_ok=True);video=root/'comparison.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),6.,(1536,700));assert writer.isOpened();modes=[('OFF',f's{plan["seed"]}_r640_a000','KALMAN ONLY'),('ON',f's{plan["seed"]}_r640_a025','KF + RESIDUAL MLP'),('DROP',f's{plan["seed"]}_r640_drop_{c["case"]}','TARGET CORRECTION OFF ONCE')];arrays={};hits={};oldids={}
        for mode,variant,title in modes:
            a=np.loadtxt(OUT/'tracking'/phase/'MOT17/trackers'/variant/'data'/f'{scene}.txt',delimiter=',',ndmin=2);arrays[mode]=a;hits[mode]={int(r['frame']):r for r in matches if r['variant']==variant and r['sequence']==scene and int(r['gt_id'])==c['GT_id']};row=next(x for x in summary if x['case']==c['case'] and x['mode']==mode);oldids[mode]=int(row['previous_matched_ID']) if row['previous_matched_ID'] not in ('','None') else None
        fallback=gt[(gt[:,0]==c['original_event_frame'])&(gt[:,1]==c['GT_id'])][0,2:6].copy();fallback[2:]+=fallback[:2];num=0
        for frame in range(c['clip_start'],c['clip_end']+1):
            original=info['first_original_frame']+frame-1;image=cv2.imread(str(DATA/scene/'img1'/f'{original:06d}.jpg'));assert image is not None;rows=gt[(gt[:,0]==original)&(gt[:,1]==c['GT_id'])];gb=fallback.copy()
            if len(rows)==1:gb=rows[0,2:6].copy();gb[2:]+=gb[:2]
            center=(gb[:2]+gb[2:])/2;wh=gb[2:]-gb[:2];cw=max(wh[0]*3,180);ch=max(wh[1]*1.8,220);left=max(0,int(center[0]-cw/2));top=max(0,int(center[1]-ch/2));right=min(image.shape[1],int(center[0]+cw/2));bottom=min(image.shape[0],int(center[1]+ch/2));canvas=np.full((700,1536,3),247,np.uint8);cv2.putText(canvas,f'{c["case"]} | {scene} | original frame {original} | GT person {c["GT_id"]}',(20,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(40,55,65),1,cv2.LINE_AA)
            if frame==c['frame']:cv2.putText(canvas,'SELECTED ACTUAL ID-SWITCH FRAME',(1030,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(40,40,190),2,cv2.LINE_AA)
            for col,(mode,variant,title) in enumerate(modes):
                roi=image[top:bottom,left:right].copy();rect(gb,[left,top],(50,165,70),'',roi);hit=hits[mode].get(frame);a=arrays[mode];present=a[a[:,0]==frame];matched_id=None if hit is None else int(hit['track_id']);old=oldids[mode]
                if old is not None and old!=matched_id:
                    prior=present[present[:,1]==old]
                    if len(prior):b=prior[0,2:6].copy();b[2:]+=b[:2];rect(b,[left,top],(30,150,220),'',roi)
                if matched_id is not None:
                    rr=present[present[:,1]==matched_id];assert len(rr)==1;b=rr[0,2:6].copy();b[2:]+=b[:2];rect(b,[left,top],(50,70,215) if hit['IDSW']=='True' else (170,110,20),'',roi)
                scale=min(490/roi.shape[1],535/roi.shape[0]);rw,rh=round(roi.shape[1]*scale),round(roi.shape[0]*scale);resized=cv2.resize(roi,(rw,rh));x=col*512+(512-rw)//2;y=105+(535-rh)//2;canvas[y:y+rh,x:x+rw]=resized;cv2.putText(canvas,title,(col*512+14,58),cv2.FONT_HERSHEY_SIMPLEX,.52,(45,60,70),1,cv2.LINE_AA);status='No evaluator match' if hit is None else f'Track {matched_id}'+('  ID SWITCH' if hit['IDSW']=='True' else '');cv2.putText(canvas,status,(col*512+14,84),cv2.FONT_HERSHEY_SIMPLEX,.58,(40,40,195) if hit and hit['IDSW']=='True' else (60,80,85),1,cv2.LINE_AA)
            cv2.putText(canvas,'Green: GT annotation | blue/red: evaluator-matched track | orange: previous ID output',(18,660),cv2.FONT_HERSHEY_SIMPLEX,.5,(60,75,85),1,cv2.LINE_AA);cv2.putText(canvas,f'Slow playback 6 fps (source {info["fps"]} fps). GT-guided display crop only; tracking used full frames.',(18,685),cv2.FONT_HERSHEY_SIMPLEX,.5,(60,75,85),1,cv2.LINE_AA);writer.write(canvas);num+=1
            if frame==c['frame']:cv2.imwrite(str(root/'event.png'),canvas)
        writer.release();cap=cv2.VideoCapture(str(video));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==num and cap.read()[0];cap.release();meta=dict(case=c['case'],frames=num,playback_fps=6,source_fps=info['fps'],first_original_frame=info['first_original_frame']+c['clip_start']-1,last_original_frame=info['first_original_frame']+c['clip_end']-1,GT_for_display_only=True,actual_evaluator_matches_used=True,video=str(video));(root/'video.json').write_text(json.dumps(meta,indent=2));clips.append(meta);print('RENDERED',c['case'],num,flush=True)
    (OUT/'video_checks.json').write_text(json.dumps(clips,indent=2))
if __name__=='__main__':main()

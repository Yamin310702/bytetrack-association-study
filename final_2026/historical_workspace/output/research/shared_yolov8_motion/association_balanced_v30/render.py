from pathlib import Path
import json
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';DATA=Path.home()/'Downloads/MOT17/train'
def main():
    scene='MOT17-09-FRCNN';layout=json.loads((OUT/'layout.json').read_text());info=layout['splits']['validation'][scene];modes=[('IoU','Original IoU assignment'),('Appearance','Frozen appearance prior'),('Uniform','Uniform-trained association MLP'),('Balanced','Category-balanced association MLP')];preds={};sourcehash={}
    import hashlib
    for kind,title in modes:
        source=HERE.parent/'association_ranker_v29/results' if kind=='Uniform' else OUT
        method='Learned' if kind in ['Uniform','Balanced'] else kind
        p=source/'tracking/validation/MOT17/trackers'/f's20261201_r640_{method}'/'data'/f'{scene}.txt';preds[kind]=np.loadtxt(p,delimiter=',',ndmin=2);sourcehash[kind]=hashlib.sha256(p.read_bytes()).hexdigest()
    video=OUT/'balanced_comparison90.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'avc1'),10.,(1920,1140));assert writer.isOpened()
    for frame in range(1,91):
        original=info['first_original_frame']+frame-1;image=cv2.imread(str(DATA/scene/'img1'/f'{original:06d}.jpg'));assert image is not None;canvas=np.zeros((1140,1920,3),np.uint8);cv2.putText(canvas,f'Frozen YOLO + OSNet | {scene} | frame {original} | same fixed detector, seed01 | IDs are local to each panel',(16,34),cv2.FONT_HERSHEY_SIMPLEX,.72,(230,235,240),1,cv2.LINE_AA)
        for index,(kind,title) in enumerate(modes):
            tile=cv2.resize(image,(960,540));sx=960/image.shape[1];sy=540/image.shape[0];rows=preds[kind];rows=rows[rows[:,0]==frame]
            for row in rows:
                tid=int(row[1]);x,y,w,h=row[2:6];color=(40+(tid*37)%180,40+(tid*71)%180,40+(tid*101)%180);p1=(round(x*sx),round(y*sy));p2=(round((x+w)*sx),round((y+h)*sy));cv2.rectangle(tile,p1,p2,color,1);cv2.putText(tile,f'T{tid}',(p1[0],max(42,p1[1]-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
            cv2.rectangle(tile,(0,0),(960,35),(30,40,45),-1);cv2.putText(tile,title+f' | outputs {len(rows)}',(15,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(235,240,245),1,cv2.LINE_AA);left=(index%2)*960;top=60+(index//2)*540;canvas[top:top+540,left:left+960]=tile
        writer.write(canvas)
        if frame==45:cv2.imwrite(str(OUT/'balanced_poster.png'),canvas)
    writer.release();cap=cv2.VideoCapture(str(video));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==90;(OUT/'comparison_video.json').write_text(json.dumps(dict(frames=90,playback_fps=10,source_fps=info['fps'],fixed_seed=20261201,experiment='association_balanced_v30',GT_used=False,source_MOT_sha256=sourcehash,first_original_frame=info['first_original_frame'],not_accuracy_proof=True),indent=2));print('FOUR-PREDICTOR VIDEO COMPLETE')
if __name__=='__main__':main()

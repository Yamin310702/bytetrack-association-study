"""Run the pretrained detector and custom tracker on a video (CPU OpenCV)."""
import argparse
import csv
from pathlib import Path
import sys
import cv2

# Load the self-contained custom tracker before adding the pretrained adapter.
from tracker import Tracker,VARIANTS
PROJECT=Path(__file__).resolve().parents[1]/'custom_opencv_tracker'
sys.path.insert(0,str(PROJECT))
from demo import YoloXDetector,draw

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,default=PROJECT/'models/object_detection_yolox_2022nov.onnx')
    p.add_argument('--variant',choices=VARIANTS,default='baseline')
    p.add_argument('--max-frames',type=int)
    args=p.parse_args();cv2.setNumThreads(2)
    if args.max_frames is not None and args.max_frames<1:p.error('--max-frames must be positive')
    cap=cv2.VideoCapture(str(args.input));writer=None
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open {args.input}')
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0:raise ValueError('Invalid source FPS')
        tracker=Tracker(args.variant,buffer=round(fps));detector=YoloXDetector(args.model)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        frame_id=0
        with args.output.with_suffix('.csv').open('w',newline='') as f:
            rows=csv.writer(f);rows.writerow(['frame','track_id','x1','y1','x2','y2','score','stage'])
            while True:
                ok,frame=cap.read()
                if not ok:break
                frame_id+=1;obs=tracker.update(detector.detect(frame))
                if writer is None:
                    for codec in ('avc1','mp4v'):
                        writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*codec),fps,frame.shape[1::-1])
                        if writer.isOpened():break
                        writer.release()
                    if not writer.isOpened():raise ValueError('Cannot open video writer')
                for o in obs:rows.writerow([frame_id,o.track_id,*o.detection.xyxy,o.detection.score,o.stage])
                draw(frame,obs,frame_id,args.variant)
                cv2.putText(frame,'ORANGE: low-score association / recovery',(15,90),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,180,255),2)
                writer.write(frame)
                if frame_id%100==0:print('Processed',frame_id,'frames',flush=True)
                if args.max_frames and frame_id>=args.max_frames:break
        if not frame_id:raise ValueError('Video contained no readable frames')
        print('Saved',args.output)
    finally:
        cap.release()
        if writer is not None:writer.release()

if __name__=='__main__':main()

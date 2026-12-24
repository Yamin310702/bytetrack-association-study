"""Actual cached YOLOv8n own-D vs official outputs; no extra inference or speed claim."""
import json,sys,subprocess
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent.parent

def main():
 scene='MOT17-05-FRCNN';info=json.loads((ROOT/'official_controlled_comparison_review/split_info.json').read_text())[scene];methods=['D_two_stage','official_reference'];data={m:np.loadtxt(OUT/'MOT17/trackers'/m/'data'/(scene+'.txt'),delimiter=',',ndmin=2) for m in methods};frames=140;size=(1280,530);path=OUT/'example_comparison.mp4'
 rawpath=OUT/'example_comparison_raw.mp4';writer=cv2.VideoWriter(str(rawpath),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],size);codec='H264/libx264'
 assert writer.isOpened();panels=[]
 for frame in range(1,frames+1):
  original=info['first_original_frame']+frame-1;image=cv2.imread(str(Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg'));assert image is not None;canvas=np.full((size[1],size[0],3),246,dtype=np.uint8)
  for i,method in enumerate(methods):
   im=image.copy();rr=data[method];rr=rr[rr[:,0]==frame]
   for q in rr:
    tid=int(q[1]);color=(int(60+tid*37%170),int(70+tid*59%170),int(60+tid*83%170));left,top,width,height=q[2:6];x1,y1,x2,y2=map(int,[left,top,left+width,top+height]);cv2.rectangle(im,(x1,y1),(x2,y2),color,2);cv2.putText(im,'T'+str(tid),(x1,max(20,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
   canvas[50:530,i*640:(i+1)*640]=im;label='Own D: Kalman + Hungarian + two-stage' if i==0 else 'Pinned official ByteTrack'
   cv2.putText(canvas,label,(i*640+10,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(45,70,80),1,cv2.LINE_AA);cv2.putText(canvas,f'{scene} original frame {original}; IDs are method-local',(i*640+10,42),cv2.FONT_HERSHEY_SIMPLEX,.42,(45,70,80),1,cv2.LINE_AA)
  writer.write(canvas)
  if frame in [1,45,90,140]:panels.append(canvas.copy())
 writer.release();sys.path.insert(0,str(HERE/'media_deps'));import imageio_ffmpeg
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',str(rawpath),'-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],check=True)
 cap=cv2.VideoCapture(str(path));count=0;first=None
 while True:
  ok,im=cap.read()
  if not ok:break
  count+=1
  if first is None:first=im
 cap.release();assert count==frames and first.shape[:2]==(530,1280);sheet=np.vstack(panels);cv2.imwrite(str(OUT/'example_comparison.png'),sheet)
 (OUT/'visualization_checks.json').write_text(json.dumps(dict(scene=scene,frames=count,source_fps=info['fps'],codec=codec,resolution=size,cached_outputs_only=True,playback_not_inference_speed=True,IDs_method_local=True),indent=2));print('PASS',count,'frames',codec,flush=True)
if __name__=='__main__':main()

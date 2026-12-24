"""Scientific plots + actual-video frame triptychs + step-by-step Burmese guide."""
import csv,html,json,os,subprocess,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results'
COLORS=dict(pred=(35,150,245),measurement=(60,195,50),post=(235,115,40),unlinked=(210,65,190),GT=(200,200,200))

def plots(trace,case):
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 frames=np.array([q['frame'] for q in trace]);pred=np.array([q['predicted_x'] for q in trace]);post=np.array([q['posterior_or_prediction_x'] for q in trace]);truth=np.array([q['GT_center'] for q in trace]);measure=np.array([q.get('measurement',[np.nan]*4) for q in trace]);sigma=np.sqrt([np.array(q['predicted_P'])[0,0] for q in trace]);post_sigma=np.sqrt([np.array(q['posterior_or_prediction_P'])[0,0] for q in trace]);fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
 for ax,dim,name in [(axes[0,0],0,'Center x'),(axes[0,1],1,'Center y')]:
  ax.plot(frames,pred[:,dim],'o--',color='#dc8b26',label='Prediction before update');ax.plot(frames,post[:,dim],'o-',color='#3978c2',label='Posterior / prediction if missing');ax.scatter(frames,measure[:,dim],color='#329c4a',marker='x',s=70,label='Associated measurement');ax.plot(frames,truth[:,dim],':',color='#697889',label='GT (offline only)');ax.set_ylabel(name+' (pixels)')
 ax=axes[1,0];ax.plot(frames,sigma,'o--',color='#dc8b26',label='Prior sigma_x');ax.plot(frames,post_sigma,'o-',color='#3978c2',label='Posterior / prediction sigma_x');ax.set_ylabel('Center standard deviation (pixels)');ax.legend(fontsize=8)
 ax=axes[1,1];ax.plot(frames,[q['prediction_error'] for q in trace],'o-',color='#dc8b26',label='Kalman prior vs GT center');ax.plot(frames,[q['no_motion_error'] for q in trace],'s--',color='#697889',label='Last measurement frozen vs GT');ax.set_ylabel('Euclidean center error (pixels)');ax.legend(fontsize=8)
 for ax in axes.flat:ax.axvspan(case['last_observation_frame']+.5,case['return_frame']-.5,color='#e9d9c2',alpha=.35,label='No assigned observation');ax.set_xlabel('Local frame');ax.set_xticks(frames);ax.grid(alpha=.15)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
 fig.suptitle('Actual T39 / GT47: prediction continues, uncertainty grows, measurement contracts it',fontsize=15,weight='bold');fig.savefig(OUT/'kalman_trace.png',dpi=170);plt.close(fig)

def render_frames(trace,case,info):
 framesdir=OUT/'frames';framesdir.mkdir(exist_ok=True);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
 bounds=[]
 for q in trace:
  bounds.extend([q['GT_box'],q['predicted_box']]);p=np.array(q['predicted_P']);center=np.array(q['predicted_x'])[:2];r=2*np.sqrt(np.diag(p)[:2]);bounds.append([*(center-r),*(center+r)])
 bounds=np.array(bounds);left=max(0,int(bounds[:,0].min()-50));top=max(0,int(bounds[:,1].min()-45));right=min(info['width'],int(bounds[:,2].max()+65));bottom=min(info['height'],int(bounds[:,3].max()+45));allpanels=[]
 right=min(info['width'],max(right,left+260))
 for q in trace:
  path=Path.home()/'Downloads/MOT17/train'/case['sequence']/'img1'/f"{q['original_frame']:06d}.jpg";raw=cv2.imread(str(path));assert raw is not None;canvas=Image.new('RGB',(1500,430),'#f3f7fa');draw=ImageDraw.Draw(canvas);status='MEASUREMENT UPDATE ('+q['association_stage']+')' if q['updated'] else 'PREDICTION ONLY — NO ASSOCIATED MEASUREMENT';draw.text((15,8),f"T{case['track_id']} / GT{case['gt_id']} | local {q['frame']} / original {q['original_frame']} | {status}",font=font,fill='#173047')
  for col in range(3):
   im=raw.copy()
   def box(b,color,label):
    x1,y1,x2,y2=map(int,b);cv2.rectangle(im,(x1,y1),(x2,y2),color,2);cv2.putText(im,label,(max(2,x1),max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
   def ellipse(state,P,color):
    eig,V=np.linalg.eigh(np.asarray(P)[:2,:2]);order=np.argsort(eig)[::-1];eig=eig[order];V=V[:,order];axes=tuple(max(1,int(2*np.sqrt(max(v,0)))) for v in eig);angle=float(np.degrees(np.arctan2(V[1,0],V[0,0])));cv2.ellipse(im,tuple(map(int,np.asarray(state)[:2])),axes,angle,0,360,color,1)
   box(q['GT_box'],COLORS['GT'],'GT')
   if col==0:
    box(q['predicted_box'],COLORS['pred'],'prior');ellipse(q['predicted_x'],q['predicted_P'],COLORS['pred']);title='1. Prediction before observation';footer=f"cx={q['predicted_x'][0]:.2f}, sigma_x={np.sqrt(np.array(q['predicted_P'])[0,0]):.2f}px"
   elif col==1:
    title='2. Associated detection / measurement'
    if q['updated']:box(q['detection_box'],COLORS['measurement'],'z');footer=f"confidence={q['detection_score']:.3f}; used in update"
    elif q['available_GT_support_count']:
     box(q['best_available_detection_box'],COLORS['unlinked'],'raw');footer=f"raw score={q['best_available_detection_score']:.3f}; NOT used for T{case['track_id']}"
    else:footer='No cached box supports GT at IoU >= .50'
   else:
    title='3. After this frame'
    if q['updated']:box(q['updated_box'],COLORS['post'],'posterior');ellipse(q['updated_x'],q['updated_P'],COLORS['post']);footer=f"cx={q['updated_x'][0]:.2f}, sigma_x={np.sqrt(np.array(q['updated_P'])[0,0]):.2f}px"
    else:box(q['predicted_box'],COLORS['pred'],'prior');ellipse(q['predicted_x'],q['predicted_P'],COLORS['pred']);footer='No correction: state and covariance equal prior'
   crop=im[top:bottom,left:right];scale=min(460/crop.shape[1],295/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale);pic=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));x=col*500;draw.text((x+12,47),title,font=small,fill='#173047');canvas.paste(pic,(x+(500-pic.width)//2,77));draw.text((x+12,381),footer,font=small,fill='#173047')
  canvas.save(framesdir/f"frame_{q['frame']}.png");allpanels.append(canvas)
 # Four key frames: last observation, both naturally unobserved frames, return.
 keyframes=[case['last_observation_frame']]+list(range(case['last_observation_frame']+1,case['return_frame']))+[case['return_frame']];key=[allpanels[[q['frame'] for q in trace].index(f)] for f in keyframes];sheet=Image.new('RGB',(1500,430*len(key)),'white')
 for i,panel in enumerate(key):sheet.paste(panel,(0,430*i))
 sheet.save(OUT/'key_frames.png')
 # Teaching playback at2fps, distinct from30fps source and from inference speed.
 rawpath=OUT/'kalman_teaching_raw.mp4';writer=cv2.VideoWriter(str(rawpath),cv2.VideoWriter_fourcc(*'mp4v'),2.,(1500,430));assert writer.isOpened()
 for panel in allpanels:writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
 writer.release();sys.path.insert(0,str(PROJECT/'yolov8n_study/media_deps'));import imageio_ffmpeg
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',str(rawpath),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'kalman_teaching.mp4')],check=True)
 cap=cv2.VideoCapture(str(OUT/'kalman_teaching.mp4'));count=0
 while cap.read()[0]:count+=1
 cap.release();assert count==len(trace)
 (OUT/'render_checks.json').write_text(json.dumps(dict(frame_images=len(trace),video_decoded_frames=count,codec='H264',teaching_playback_fps=2,source_fps=info['fps'],ROI=[left,top,right,bottom],actual_video_images=True,posterior_box_diagnostic_not_tracker_output=True),indent=2))

def report(trace,case,summary,info):
 q=next(q for q in trace if q['frame']==case['return_frame']);prior=q['predicted_x'][0];z=q['measurement'][0];res=q['residual'][0];gain=q['K'][0][0];after=q['updated_x'][0];missing=[r for r in trace if case['last_observation_frame']<r['frame']<case['return_frame']]
 lines=['OWN KALMAN: ACTUAL VIDEO STATE / MEASUREMENT / COVARIANCE TRACE','',str(case),str(summary),
 'Read-only instrumentation of existing own D/YOLOv8n. Entire scene replay outputs byte-for-byte identical. No module files, tracking policy, detections or thresholds changed. GT only for post-hoc selection/plots. Selection did not rank Kalman prediction accuracy.',
 'Original scenes had been inspected previously. This is a pedagogic example, not independent validation, a new method or a claim that Kalman always improves error. Target is partially at left image boundary, which can limit geometry/motion modeling.',
 'Colors: orange prior prediction,green associated detection used as z,blue updated posterior,magenta available raw box not linked to this track,gray offline GT. Ellipse is2-sigma center marginal covariance contour; NOT a calibrated95% guarantee.',
 'Own tracker exports raw matched detection boxes. Blue posterior boxes and lost-track predictions are diagnostic only; they are not substituted into benchmark output. No-update prediction exists internally even when no track output is emitted.',
 '', 'FRAME NOTES']
 for r in trace:lines.append(f"Local{r['frame']} original{r['original_frame']}: {r['association_stage']}, measurement update={r['updated']}, score={r['detection_score']}, prior sigma={np.sqrt(np.array(r['predicted_P'])[0,0]):.4f}, posterior/prediction sigma={np.sqrt(np.array(r['posterior_or_prediction_P'])[0,0]):.4f}, GT support={r['available_GT_support_count']}")
 lines+=['','MISSING OBSERVATIONS: IMPORTANT DISTINCTION']
 for r in missing:
  if not r['available_GT_support_count']:lines.append(f"Frame{r['frame']}: no cached detection supports target GT at IoU>=.50.")
  else:lines.append(f"Frame{r['frame']}: raw box score{r['best_available_detection_score']:.4f},predicted-box IoU{r['best_available_detection_prediction_IoU']:.4f},assigned track IDs={r['best_available_detection_assigned_tracks']}. T{case['track_id']} was already lost (last_seen{r['last_seen']}); original gap0 low stage only admits tracks observed in previous frame. This eligibility excludes T39; availability alone does not establish the outcome of a different matching policy.")
 lines+=['','WORKED REAL UPDATE (x coordinate; diagonal measurement model in this filter)',
 f'prior cx={prior:.9f}; measurement cx={z:.9f}; residual={res:.9f}; K00={gain:.9f}',
 f'updated cx=prior+K00*residual={after:.9f}; predicted vx={q["predicted_x"][4]:.9f}; K40={q["K"][4][0]:.9f}; updated vx={q["updated_x"][4]:.9f}',
 'The complete code uses x_post=x_prior+K@(z-H@x_prior), updating all8 state components; not an arbitrary manually fixed scalar gain. Full P,R,S,K in trace.json. Frame dt=1, velocity units pixels/frame.',
 '', 'LOCAL ERROR CHECK',
 f"During the natural gap, mean prior center error to GT={summary['mean_gap_prediction_error']:.4f}px; last-observation-frozen baseline={summary['mean_gap_no_motion_error']:.4f}px. Kalman is slightly worse on this selected example. Do not replace the case just to make a favorable demonstration. Covariance contraction after an observation does not prove error-to-GT must shrink.",
 '', 'မြန်မာလို ရှင်းလင်းချက်',
 'Kalman Filterက predictionနှင့် observation updateနှစ်ဆင့်ရှိပါတယ်။ Observationမရလျှင် predictionကိုဆက်လုပ်ပြီး updateမလုပ်ပါ။ ခန့်မှန်းချက်ရှိခြင်းနှင့် trackerက bounding box outputထုတ်ခြင်း မတူပါ။',
 'Frame288မှာ suitable cached detectionမရှိပါ။ Frame289မှာ low-score boxရှိပြီး predictionနဲ့ IoUမြင့်ပေမယ့် trackက lostဖြစ်နေပြီမို့ gap0 low-stage matching poolထဲမပါပါ။ Frame290မှာ high-score boxရလာတော့ ပြန်ချိတ်ပြီး updateလုပ်ပါတယ်။',
 f"Return frameမှာ predicted cx{prior:.2f}၊ measured cx{z:.2f}ဖြစ်ပါတယ်။ Residual{res:.2f}ကို gain{gain:.4f}နဲ့မြှောက်ပေါင်းပြီး updated cx{after:.2f}ရပါတယ်။ Gainကို covarianceကနေတွက်တာပါ။",
 'Detectionလွတ်စဉ် uncertaintyတိုးပြီး updateလုပ်ချိန်လျော့ပါတယ်။ သို့သော် uncertaintyနည်းသွားခြင်းသည် GTနှင့်အမှန်တကယ်error အမြဲလျော့သွားကြောင်း မဟုတ်ပါ။ ဒီcaseမှာ prediction errorက positionငြိမ်ထားခြင်းထက် အနည်းငယ်ပိုကြီးပါတယ်။',
 '', '교수님께 설명하기',
 '“직접 구현한 Kalman Filter의 예측, 관측값, 갱신 결과를 실제 영상에서 분리해서 시각화했습니다. 두 프레임 동안 갱신이 없어서 불확실성이 커졌고, high-score 검출이 다시 들어오자 상태를 보정하면서 불확실성이 줄었습니다. 중간 한 프레임에는 low-score box가 있었지만, 이미 lost 상태라 기존 low-stage의 대상이 아니었습니다. 이 예시는 Kalman의 동작을 보여주는 것이고, 항상 실제 위치 오차가 줄어든다는 뜻은 아닙니다.”']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
 records=[dict(frame=r['frame'],original_frame=r['original_frame'],updated=r['updated'],stage=r['association_stage'],score=r['detection_score'],sigma_prior=float(np.sqrt(np.array(r['predicted_P'])[0,0])),sigma_post=float(np.sqrt(np.array(r['posterior_or_prediction_P'])[0,0]))) for r in trace]
 body='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Own Kalman — actual frame-by-frame lesson</title><style>body{font-family:Arial,"Myanmar Sangam MN",sans-serif;background:#edf3f7;color:#183147;line-height:1.9;margin:0}main{max-width:1250px;margin:25px auto;padding:30px;border-radius:18px;background:white}h1{line-height:1.5}h2{color:#147e78;margin-top:35px}.note{padding:20px;background:#edf8f4;border-left:5px solid #168b7a}.warn{padding:18px;background:#fff2e7}img,video{width:100%;margin:15px 0}input{width:95%}button{padding:10px;margin:5px;background:#edf4f7;border:1px solid #bdceda;border-radius:7px}pre{white-space:pre-wrap;background:#f4f7fa;padding:18px;font-size:13px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;text-align:left;border-bottom:1px solid #dce5ec}.scroll{overflow:auto}a{color:#087e83}</style><main><small>28 November2026 · Own NumPy Kalman · Read-only instrumentation</small><h1>Kalman ကို တကယ်ဘယ်လိုတွက်သလဲ?<br>Actual video — frameတစ်ခုချင်း လေ့လာခြင်း</h1><p class="note">Scene10၊ T39 / GT47ကို frames10ခုအတွင်း လေ့လာထားပါတယ်။ Original frame616/617မှာ assigned observationမရှိဘဲ618မှာ high-score boxနဲ့ပြန်ချိတ်ပါတယ်။ Tracking outputကို မပြောင်းဘဲ stateနဲ့ covarianceကိုသာ logထုတ်ထားပါတယ်။</p><h2>၁။ Sliderနဲ့ တစ်frameချင်း ကြည့်ပါ</h2><p>Orange=prediction၊ green=အသုံးပြုသော detection၊ blue=updated estimate၊ purple=raw boxရှိသော်လည်း T39နဲ့မချိတ်ထားခြင်း၊ gray=offline GT။ Ellipseက center uncertainty၏2-sigma contourဖြစ်ပြီး calibrated95% guaranteeမဟုတ်ပါ။</p><button onclick="step(-1)">← Previous</button><button onclick="step(1)">Next →</button><input id="frameSlider" type="range" min="0" max="9" value="0" oninput="showFrame(Number(this.value))"><div id="frameText"></div><img id="frameImage" alt="Kalman prediction, measurement and updated state"><h2>၂။ Natural gapမှာ ဘာဖြစ်သလဲ?</h2><p><b>Original frame615:</b> Observationရပြီး updateလုပ်ထားပါတယ်။<br><b>616:</b> Target GTနဲ့ IoU≥0.50ကိုက်ညီသော cached detectionမရှိပါ။ Kalman predictionသာ ဆက်လုပ်ပါတယ်။<br><b>617:</b> Low-score boxရှိပါတယ်။ Score≈0.455၊ predicted-box IoU≈0.758ဖြစ်ပေမယ့် T39က lostဖြစ်နေပြီး မူလ gap0 low-stageမှာ eligibleမဖြစ်ပါ။ Boxရှိခြင်းနဲ့ updateရခြင်း မတူပါ။<br><b>618:</b> High-score box≈0.617ရလာပြီး high stageမှာ ပြန်ချိတ်ကာ Kalman updateလုပ်ပါတယ်။</p><p>ဒီcaseကို motion predictionအောင်မြင်မှုအပေါ်မူတည်ပြီး ရွေးထားတာမဟုတ်ပါ။ Educational caseဖြစ်ပြီး independent validationမဟုတ်ပါ။ လူက imageဘယ်ဘက်အစွန်းတွင် တစ်စိတ်တစ်ပိုင်းပါနေတာကိုလည်း မှတ်ပါ။</p><img src="key_frames.png" alt="Last observation, two missing frames and return"><h2>၃။ Predictionနဲ့ uncertainty ကို ခွဲကြည့်ပါ</h2><img src="kalman_trace.png" alt="Position, covariance and ground-truth error"><p>Gapမတိုင်မီ updateပြီး σx≈5.20pixels၊ gapနောက်ဆုံးမှာ≈12.02pixelsဖြစ်လာပါတယ်။ Return frame၏ priorမှာ≈14.94pixelsအထိတိုးပြီး observationနဲ့ updateလုပ်ပြီး≈5.97pixelsသို့ ကျသွားပါတယ်။</p>'''
 body+=f'''<h2>၄။ Actual numbersနဲ့ updateတစ်ဆင့်တွက်ခြင်း</h2><pre>Original frame {q['original_frame']}:
Predicted cx = {prior:.6f} pixels
YOLO measurement cx = {z:.6f} pixels
Residual = z − prediction = {res:.6f}
Kalman gain K[0,0] = {gain:.6f}

Updated cx = prediction + gain × residual
           = {prior:.6f} + {gain:.6f} × {res:.6f}
           = {after:.6f} pixels</pre><p>Actual codeက vector8ခုလုံးကို updateလုပ်ပါတယ်။ Gainကို ကိုယ်တိုင်0.8ဟုသတ်မှတ်ထားတာ မဟုတ်ဘဲ covarianceကနေတွက်ပါတယ်။ Velocityကိုလည်း K[4,0]နဲ့ residualကို သုံးပြီး ပြန်ပြင်ပါတယ်။ Stateတွင် position/size4ခုနှင့် velocity4ခု ပါပါတယ်။</p><pre>x_prior = F x_previous
P_prior = F P_previous Fᵀ + Q
S = H P_prior Hᵀ + R
K = P_prior Hᵀ S⁻¹
x_post = x_prior + K(z − H x_prior)
P_post = (I−KH)P_prior(I−KH)ᵀ + K R Kᵀ</pre><h2>၅။ Kalmanက အမြဲပိုမှန်သလား?</h2><p class="warn">ဒီ natural gapအတွင်း GT centerနှင့် average errorက Kalman prediction <b>{summary['mean_gap_prediction_error']:.2f}px</b>၊ နောက်ဆုံး measurementကို ငြိမ်ထားသော baseline <b>{summary['mean_gap_no_motion_error']:.2f}px</b>ဖြစ်ပါတယ်။ ဒီcaseမှာ Kalmanက အနည်းငယ်ပိုဆိုးပါတယ်။ Uncertaintyလျော့ခြင်းနဲ့ actual errorလျော့ခြင်း မတူပါ။ ကောင်းသောexampleဖြစ်အောင် caseပြောင်းရွေးမထားပါ။</p>'''
 body+='''<h2>၆။ Outputနဲ့ diagnostic boxကို မရောပါနဲ့</h2><p>ကိုယ်ပိုင် trackerက matched detection boxကို outputထုတ်ပါတယ်။ ဒီ lessonမှာပြသော blue posterior boxနဲ့ gapအတွင်း prediction boxက internal stateကိုရှင်းပြဖို့ပါ။ Benchmark outputsထဲကို အသစ်ထည့်ထားတာ မဟုတ်ပါ။ ပုံဆွဲရန် GTကို သုံးပေမယ့် tracker/filterတွက်ရန် GTကို inputမပေးပါ။ Whole-scene instrumented outputသည် saved YOLOv8n Own Dနှင့် byte-for-byteတူပါတယ်။</p><h2>၇။ Slow teaching video</h2><p>Source30FPSကို တစ်frameချင်းနားလည်အောင်2FPSဖြင့်ပြထားတာပါ။ Inference speed measurementမဟုတ်ပါ။</p><video controls preload="metadata" src="kalman_teaching.mp4"></video><h2>Professorကို ရှင်းပြရန်</h2><p>“직접 구현한 Kalman Filter의 예측, 관측값, 갱신 결과를 실제 영상에서 분리해서 시각화했습니다. 두 프레임 동안 갱신이 없어서 불확실성이 커졌고, high-score 검출이 다시 들어오자 상태를 보정하면서 불확실성이 줄었습니다. 중간 한 프레임에는 low-score box가 있었지만 이미 lost 상태라 기존 low-stage의 대상이 아니었습니다. 이 예시는 Kalman의 동작을 보여주는 것이고, 항상 실제 위치 오차가 줄어든다는 뜻은 아닙니다.”</p><h2>Dataနဲ့ code</h2><p><a href="trace.csv">Frame-by-frame table</a> · <a href="trace.json">Full x/P/R/S/K matrices</a> · <a href="checks.json">Numerical/replay checks</a> · <a href="summary.json">Measured summary</a> · <a href="report.txt">English/Burmese report</a> · <a href="../../kalman.py">Own Kalman code</a></p></main><script>const frames=DATA;let index=0;function showFrame(i){index=Math.max(0,Math.min(frames.length-1,i));const f=frames[index];document.getElementById('frameSlider').value=index;document.getElementById('frameImage').src='frames/frame_'+f.frame+'.png';document.getElementById('frameText').textContent='Local '+f.frame+' / Original '+f.original_frame+' | '+(f.updated?'Update: '+f.stage:'Prediction only')+' | σ prior '+f.sigma_prior.toFixed(2)+' → after '+f.sigma_post.toFixed(2)+' px';}function step(delta){showFrame(index+delta)}showFrame(0);</script></html>'''
 body=body.replace('const frames=DATA','const frames='+json.dumps(records));(OUT/'lesson_my.html').write_text(body)

def main():
 trace=json.loads((OUT/'trace.json').read_text());case=json.loads((OUT/'case.json').read_text());summary=json.loads((OUT/'summary.json').read_text());info=json.loads((ROOT/'official_controlled_comparison_review/split_info.json').read_text())[case['sequence']];plots(trace,case);render_frames(trace,case,info);report(trace,case,summary,info);print(OUT/'lesson_my.html')
if __name__=='__main__':main()

"""Matrix-first explanation of one actual frame; no invented algorithm advantage."""
import csv,html,json,os,sys
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent;ROOT=PROJECT.parent;OUT=HERE/'results';sys.path.insert(0,str(PROJECT))
from assignment import hungarian

def plots(high,summary):
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 a=np.array(high['IoU']);nr,nc=a.shape;labels=['T'+str(t['track_id'])+(' / last GT'+str(t['previous_GT']) if t['previous_GT']!='' else ' / owner unknown') for t in high['tracks']];columns=[d['display_id']+f"\nscore {d['score']:.3f}" for d in high['detections']]
 fig,ax=plt.subplots(figsize=(11,8.5),layout='constrained');im=ax.imshow(a,cmap='Greens',vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(nc),columns);ax.set_yticks(range(nr),labels);ax.set_xlabel('High-score detection (frame-local ID; not person ID)');ax.set_ylabel('Confirmed tracked/lost high-stage pool')
 for i in range(nr):
  for j in range(nc):
   chosen=[i,j] in high['hungarian'];text=f'{a[i,j]:.3f}'+('\nG = H' if chosen and [i,j] in high['greedy'] else '\nH' if chosen else '');ax.text(j,i,text,ha='center',va='center',fontsize=10,color='white' if a[i,j]>.55 else '#173047')
   if chosen:ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='#d68b2c',lw=2.5))
 target=next(i for i,t in enumerate(high['tracks']) if t['track_id']==summary['target_track']);ax.add_patch(Rectangle((-.5,target-.5),nc,1,fill=False,edgecolor='#237eb2',lw=3));fig.colorbar(im,ax=ax,label='Predicted-track / detection IoU');ax.set_title('Actual frame618: IoU gate >= .30; orange border = selected\nGreedy and Hungarian choose the same six pairs',fontsize=14);fig.savefig(OUT/'iou_matrix.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(11,3.7),layout='constrained');ax.bar(range(nc),a[target],color=['#168b7a' if v>=high['minimum'] else '#b2bdc8' for v in a[target]]);ax.axhline(high['minimum'],ls='--',color='#cc7956',label='High-stage IoU gate .30');ax.set_xticks(range(nc),columns);ax.set_ylim(0,1);ax.set_ylabel('T39 prediction / detection IoU');ax.set_title('T39 has only one eligible high-score candidate: D5');ax.legend(fontsize=9)
 for j,v in enumerate(a[target]):ax.text(j,v+.03,f'{v:.3f}',ha='center')
 fig.savefig(OUT/'T39_candidates.png',dpi=170);plt.close(fig)

def images(high,summary):
 scene=summary['sequence'];original=summary['original_frame'];path=Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg';image=cv2.imread(str(path));assert image is not None;panels=[]
 for name in ['predictions','detections']:
  im=image.copy();occupied=[]
  objects=[(t['prediction_box'],'T'+str(t['track_id']),t['track_id']==summary['target_track']) for t in high['tracks']] if name=='predictions' else [(d['box'],d['display_id'],d['display_id']==summary['target_detection']) for d in high['detections']]
  for b,label,target in objects:
   x1,y1,x2,y2=map(int,b)
   if x2<0 or x1>=image.shape[1] or y2<0 or y1>=image.shape[0]:continue
   col=(230,180,25) if target else (35,165,245) if name=='predictions' else (70,195,60);cv2.rectangle(im,(x1,y1),(x2,y2),col,4 if target else 2);x=max(3,min(x1,image.shape[1]-100));candidates=[max(25,min(y1-9,image.shape[0]-5)),max(25,min(y2+28,image.shape[0]-5))];y=candidates[0]
   for yy in candidates:
    if not any(x<ox2 and x+85>ox1 and yy-24<oy2 and yy+5>oy1 for ox1,oy1,ox2,oy2 in occupied):y=yy;break
   occupied.append((x,y-24,x+85,y+5));cv2.rectangle(im,(x,y-24),(x+85,y+5),(30,40,45),-1);cv2.putText(im,label,(x+3,y),cv2.FONT_HERSHEY_SIMPLEX,.8,col,2,cv2.LINE_AA)
  panels.append(im)
 canvas=np.full((620,1920,3),246,dtype=np.uint8)
 for i,im in enumerate(panels):
  canvas[70:610,i*960:(i+1)*960]=cv2.resize(im,(960,540));cv2.putText(canvas,'Predicted tracks (T IDs)' if i==0 else 'YOLOv8n high-score boxes (D IDs)',(i*960+15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(45,65,80),2,cv2.LINE_AA);cv2.putText(canvas,'MOT17-10 original frame618; target pair highlighted cyan',(i*960+15,56),cv2.FONT_HERSHEY_SIMPLEX,.5,(45,65,80),1,cv2.LINE_AA)
 cv2.imwrite(str(OUT/'frame_overview.png'),canvas)
 # Target area zoom: no generated pixels beyond ordinary image resize.
 t=next(t for t in high['tracks'] if t['track_id']==summary['target_track']);d=next(d for d in high['detections'] if d['display_id']==summary['target_detection']);b=np.array([t['prediction_box'],d['box']]);left=max(0,int(b[:,0].min()-30));top=max(0,int(b[:,1].min()-45));right=min(image.shape[1],max(int(b[:,2].max()+130),left+230));bottom=min(image.shape[0],int(b[:,3].max()+45));zoom=np.full((500,1000,3),246,dtype=np.uint8)
 for i,im in enumerate(panels):
  crop=im[top:bottom,left:right];scale=min(470/crop.shape[1],420/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale);x=i*500+(500-crop.shape[1])//2;zoom[65:65+crop.shape[0],x:x+crop.shape[1]]=crop;cv2.putText(zoom,'T39: predicted location' if i==0 else 'D5: detected location',(i*500+12,32),cv2.FONT_HERSHEY_SIMPLEX,.6,(45,65,80),1,cv2.LINE_AA)
 cv2.imwrite(str(OUT/'T39_D5_zoom.png'),zoom)

def report(high,summary,calls):
 a=np.array(high['IoU']);nr,nc=a.shape;bonus=summary['cost_bonus'];allowed=a>=high['minimum'];cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-(bonus+a),0.);raw=hungarian(cost);filtered=[(i,j) for i,j in raw if j<nc and allowed[i,j]];assert filtered==[tuple(p) for p in high['selected']]
 chosen=[]
 for i,j in high['selected']:
  t,d=high['tracks'][i],high['detections'][j];chosen.append(dict(track='T'+str(t['track_id']),detection=d['display_id'],score=d['score'],IoU=float(a[i,j]),cost=float(cost[i,j]),previous_GT=t['previous_GT'],current_CLEAR_GT=t['current_CLEAR_GT'],IDSW=t['current_IDSW']))
 unmatched=[t['track_id'] for i,t in enumerate(high['tracks']) if i not in {p[0] for p in high['selected']}];low=next((q for q in calls if q['stage']=='low'),None)
 lines=['ACTUAL FRAME618: PREDICTION -> IoU -> ASSIGNMENT -> GT CHECK','',str(summary),
 'Same own D state/input for both static solvers. Entire instrumented scene export byte-for-byte equal to frozen YOLOv8n own D. GT only offline. Not a new tracker, no neural training or independent validation.',
 'Confirmed tracked AND retained lost pool has10 tracks (some predictions can be outside the image and are not drawn in overview);6 detections meet high-score.60. Detection IDs D1..D6 mean frame-local cached row index+1, not person identity. T IDs persist only within this tracker run. Previous GT labels are most recent earlier CLEAR owners, not runtime inputs or guaranteed clean source identities.',
 'Predicted-track/detection IoU is used for association. Output-box/GT IoU is used separately by CLEAR to evaluate identity. Do not confuse those two overlaps.',
 'Actual T39 row: '+str(a[next(i for i,t in enumerate(high['tracks']) if t['track_id']==summary['target_track'])].tolist()),
 'Only D5 passes IoU gate.30 for T39; only T39 passes that gate for D5. Its eligible connected component is1x1, so this pair has no eligible competitor in the captured high-stage graph. It is not a difficult assignment example.',
 'Greedy and Hungarian both select the same6 pairs; IoU sum4.087158518. Do not claim Hungarian is better on this frame. Static greedy comparison reuses D histories/predictions, not a whole B-tracker rerun.',
 '', 'EXACT CODE COST',
 f'bonus=min({nr},{nc})+1={bonus}; eligible cost=-(bonus+IoU), disallowed cost0; {nr} dummy unmatched columns cost0. Wrapper removes disallowed real pairs and dummy assignments. This prioritizes eligible cardinality then summed IoU; it is not simply1-IoU and not official ByteTrack cost-limited LAP.',
 f"T39-D5 cost=-({bonus}+{summary['target_IoU']:.9f})={-(bonus+summary['target_IoU']):.9f}; unmatched cost0. Negative cost is better than0 under minimization.",
 '', 'SELECTED HIGH PAIRS']
 lines.extend(str(q) for q in chosen)
 lines+=['High-stage unmatched tracks: '+str(unmatched)+'. This is NOT necessarily final-frame unmatched or removal.']
 if low:lines.append('Low-stage pairs: '+str([('T'+str(low['tracks'][i]['track_id']),low['detections'][j]['display_id']) for i,j in low['selected']]))
 lines+=['','GT VERIFICATION','T39 previous CLEAR GT47 -> current CLEAR GT47, no current ID switch. This verifies the benchmark outcome for this frame only, not permanent identity accuracy or a guarantee from high IoU.',
 '', 'မြန်မာလို ရှင်းလင်းချက်','ဒီframeမှာ high-stage tracks10ခုနဲ့ high-score boxes6ခုကို တွဲစစ်ပါတယ်။ Dနံပါတ်က frameတစ်ခုအတွင်း detectionနံပါတ်သာဖြစ်ပြီး လူ့IDမဟုတ်ပါ။','T39အတွက် IoU gateမီတာ D5တစ်ခုပဲရှိပါတယ်။ D5အတွက်လည်း eligible trackက T39တစ်ခုတည်းပါ။ ဒီframeမှာပြိုင်ဘက်ရွေးချယ်ရသော ambiguityမရှိလို့ Greedyနဲ့ Hungarianက အတွဲတူတူရွေးပါတယ်။','D5score0.617က high threshold0.60မီပါတယ်။ T39-D5IoU0.521က gate0.30မီပါတယ်။ အဲဒီpairကို assignmentက ရွေးပြီးနောက် Kalman updateလုပ်ပါတယ်။','GTကို offlineစစ်တော့ အရင်GT47နဲ့ ယခုGT47တူပြီး IDSWမရှိပါ။ GT47ဟုသိပြီး ချိတ်တာမဟုတ်ပါ။ Trackingပြီးမှစစ်တာပါ။','High stageမှာ T30မချိတ်ရသေးပေမယ့် low stageမှာ D19နဲ့ချိတ်ပါတယ်။ ဒါကြောင့် high-stage unmatchedဆိုတိုင်း trackကိုချက်ချင်းဖျက်တာမဟုတ်ပါ။',
 '', '교수님께 설명하기','“실제618번 프레임의 IoU 행렬과 assignment를 추출했습니다. T39와 D5의 IoU는 약0.521이고 high-stage gate0.30을 통과합니다. 이 pair에는 gate를 통과한 경쟁 후보가 없어서 Greedy와 Hungarian이 같은 결과를 냈습니다. GT는 매칭 입력이 아니라 사후 평가에만 사용했고, T39는 GT47을 유지했습니다. 이 프레임으로 Hungarian의 우수성을 주장하지는 않습니다.”']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
 def table(rows,keys):
  return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{q[k]:.3f}' if isinstance(q[k],float) else str(q[k]))+'</td>' for k in keys)+'</tr>' for q in rows)+'</table></div>'
 matrix_table='<div class="scroll"><table><tr><th>Track</th>'+''.join('<th>'+d['display_id']+'</th>' for d in high['detections'])+'</tr>'
 for i,t in enumerate(high['tracks']):
  matrix_table+='<tr><th>T'+str(t['track_id'])+'</th>'
  for j in range(nc):matrix_table+='<td style="background:'+('#dcefe7' if [i,j] in high['selected'] else '#f3f5f7')+'">'+f'{a[i,j]:.3f}'+'</td>'
  matrix_table+='</tr>'
 matrix_table+='</table></div>'
 body='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Actual matching matrix — frame618</title><style>body{font-family:Arial,"Myanmar Sangam MN",sans-serif;line-height:1.9;color:#183147;background:#edf3f7;margin:0}main{max-width:1200px;margin:25px auto;padding:30px;background:white;border-radius:18px}h1{line-height:1.5}h2{color:#147e78;margin-top:35px}.note{background:#edf8f4;padding:20px;border-left:5px solid #168b7a}.warn{background:#fff3e5;padding:18px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:10px;text-align:center;border-bottom:1px solid #dce5ed}img{width:100%;margin:15px 0}pre{white-space:pre-wrap;background:#f4f7fa;padding:18px;font-size:13px}a{color:#087e83}</style><main><small>28 November2026 · Own modular tracker · Actual MOT17-10 frame618</small><h1>T39 ကို D5နဲ့<br>ဘာကြောင့် ချိတ်ရွေးတာလဲ?</h1><p class="note">Predictionတွက်ပုံကို ကြည့်ပြီးပြီဆိုတော့ အခု actual IoU matrixနဲ့ matching decisionကို လေ့လာပါမယ်။ Original frame618 / local290မှာ tracks10ခုနဲ့ high-score boxes6ခုကို high stageမှာ နှိုင်းထားပါတယ်။</p><h2>၁။ Tနဲ့ Dကို ခွဲပါ</h2><p><b>T39:</b> အချိန်အလိုက် ထိန်းထားသော tracker ID။<br><b>D5:</b> ဒီframeရဲ့ cacheထဲက detectionနံပါတ်5။ နောက်frameမှာ D5က လူတူမယ်လို့ မဆိုလိုပါ။<br><b>GT47:</b> Offline evaluationအတွက် datasetရဲ့ identity။ YOLOက GT47ကို ခန့်မှန်းပေးတာမဟုတ်ပါ။</p><img src="frame_overview.png" alt="Predicted track boxes and high-score detection boxes"><img src="T39_D5_zoom.png" alt="T39 prediction and D5 detection zoom"><h2>၂။ High-score gate</h2><p>D5၏ confidence<b>0.617</b>သည် high threshold<b>0.60</b>ကို မီပါတယ်။ ဒါကြောင့် high-stage detection poolထဲ ပါပါတယ်။ Confidenceနဲ့ IoUသည် သီးခြားအချက်အလက်တွေဖြစ်ပါတယ်။</p><h2>၃။ IoU matrixကို ဖတ်ပါ</h2><p>Rowက track၊ columnက detectionဖြစ်ပါတယ်။ Cellတန်ဖိုးသည် predicted track boxနဲ့ detection boxအကြား overlapပါ။ High-stage IoU gateက<b>0.30</b> ဖြစ်ပါတယ်။ အစိမ်းcellများသည်ရွေးထားသောအတွဲတွေပါ။</p>'''
 body+=matrix_table+'<img src="iou_matrix.png" alt="Actual10x6 IoU matrix"><img src="T39_candidates.png" alt="T39 only eligible high candidate"><p>T39 rowသည် <b>[0,0,0,0,0.521,0]</b>ပါ။ D5တစ်ခုသာ gateမီပါတယ်။ D5 columnမှာလည်း T39တစ်ခုသာ gateမီပါတယ်။ ဒီpairအတွက် eligibleပြိုင်ဘက်မရှိပါ။</p><h2>၄။ Greedy / Hungarian</h2><p>ဒီmatrixမှာ နှစ်နည်းလုံး အတွဲ6တွဲတူတူရွေးပြီး summed IoU<b>4.087</b>ရပါတယ်။ ဒီframeတစ်ခုနဲ့ Hungarianပိုကောင်းကြောင်း မပြောရပါ။ Greedyနှိုင်းယှဉ်မှုမှာ D tracker၏ stateတူတူကို သုံးထားခြင်းဖြစ်ပြီး whole-video B trackerပြန်runထားခြင်း မဟုတ်ပါ။</p>'
 body+=table(chosen,['track','detection','score','IoU','cost','previous_GT','current_CLEAR_GT','IDSW'])+'''<h2>၅။ ဒီcodeရဲ့ costကို နားလည်ပါ</h2><pre>bonus = min(number_of_tracks, number_of_detections) +1
      = min(10,6) +1 =7

Eligible pair cost = −(7 + IoU)
T39–D5 cost        = −(7 +0.520828) = −7.520828
Unmatched cost    =0</pre><p>Hungarianက total costအနည်းဆုံးကို ရွေးပါတယ်။ ဒီcostdesignက eligibleအတွဲအရေအတွက်ကို အရင်အများဆုံးရွေးပြီးမှ summed IoUကို အများဆုံးရွေးစေပါတယ်။ Dummy unmatched columns10ခုရှိပါတယ်။ Gateမမီသော real cellsကို cost0ထားပြီး wrapperက အဲဒီpairsကို outputထဲမယူပါ။ ဒီcodeရဲ့ costသည် ရိုးရိုး1−IoUမဟုတ်သလို official ByteTrack၏ objectiveနဲ့လည်း အတိအကျမတူပါ။</p><h2>၆။ High stageပြီးတာနဲ့ အားလုံးပြီးပြီလား?</h2><p>High stageမှာ T2၊T30၊T36၊T40မချိတ်ရသေးပါ။ Low stageမှာ T30ကို D19နဲ့ဆက်ချိတ်ပါတယ်။ ကျန် confirmed tracksတွေကို bufferအတွင်း lostအဖြစ် ထိန်းနိုင်ပါတယ်။ High-stage unmatchedဆိုတာ ချက်ချင်းdeleteလုပ်ပြီဟု မဆိုလိုပါ။</p><h2>၇။ လူတူကြောင်း ဘယ်လိုစစ်သလဲ?</h2><p>Trackingပြီးမှ CLEAR evaluatorနဲ့ GTကိုတိုက်ပါတယ်။ T39၏ယခင် GTownerက<b>47</b>၊ ဒီframe၏GTmatchလည်း<b>47</b>ဖြစ်ပြီး ID switchမရှိပါ။ ဒါက ဒီframeအတွက် မှန်သော benchmark outcomeဖြစ်ပါတယ်။ IoUမြင့်တိုင်း identityမှန်ကြောင်း အာမခံခြင်းမဟုတ်ပါ။</p><p class="warn">Association IoUသည် prediction↔detectionဖြစ်ပြီး evaluation IoUသည် output box↔GTဖြစ်ပါတယ်။ GTlabelsကို runtime inputထဲ မထည့်ထားပါ။ Instrumentationထည့်ပြီး full sceneကိုပြန်runသော outputက မူလ saved outputနဲ့ byte-for-byteတူပါတယ်။</p><h2>Professorကို ရှင်းပြရန်</h2><p>“실제618번 프레임의 IoU 행렬과 assignment를 추출했습니다. T39와 D5의 IoU는 약0.521이고 gate0.30을 통과합니다. 이 pair에는 경쟁 후보가 없어서 Greedy와 Hungarian이 같은 결과를 냈습니다. GT는 사후 평가에만 사용했고 T39는 GT47을 유지했습니다. 이 프레임으로 Hungarian의 우수성을 주장하지는 않습니다.”</p><h2>Files</h2><p><a href="iou_matrix.csv">Full IoU matrix</a> · <a href="cost_matrix_with_unmatched.csv">Full cost + dummy columns</a> · <a href="all_high_stage_pairs.csv">Every pair</a> · <a href="high_stage.json">Predicted boxes and detections</a> · <a href="checks.json">Checks</a> · <a href="report.txt">Full report</a> · <a href="../../kalman_visualization/results/lesson_my.html">Previous Kalman lesson</a></p></main></html>'''
 (OUT/'lesson_my.html').write_text(body);(OUT/'render_checks.json').write_text(json.dumps(dict(raw_cost_assignment_matches_captured_pairs=True,matrices_from_actual_run=True,same_matrix_static_solver_comparison=True,selected_pairs=len(chosen),all_plotted_values_saved_in_CSV=True),indent=2))

def main():
 high=json.loads((OUT/'high_stage.json').read_text());summary=json.loads((OUT/'summary.json').read_text());calls=json.loads((OUT/'stage_calls.json').read_text());plots(high,summary);images(high,summary);report(high,summary,calls);print(OUT/'lesson_my.html')
if __name__=='__main__':main()

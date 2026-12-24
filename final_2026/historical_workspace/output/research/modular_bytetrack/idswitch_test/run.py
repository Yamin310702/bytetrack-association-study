"""GT-based ID switch event audit for frozen own-module A-D tracking outputs.
No new detector inference, training or threshold changes. GT only in offline evaluation/figures.
"""
import csv,html,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PROJECT=HERE.parent;ROOT=PROJECT.parent
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as context
c=context.c
METHODS=['A_iou_greedy','B_kalman_greedy','C_kalman_hungarian','D_two_stage']
LABELS={'A_iou_greedy':'A: IoU + greedy','B_kalman_greedy':'B: + Kalman','C_kalman_hungarian':'C: Hungarian','D_two_stage':'D: + low score'}
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
 if rows:c.c.write(p,rows)
 else:p.write_text('')
def iou(a,b):
 a=np.asarray(a).reshape(-1,4);b=np.asarray(b).reshape(-1,4);wh=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0);inter=wh.prod(-1);union=np.add((a[:,2:]-a[:,:2]).prod(-1)[:,None],(b[:,2:]-b[:,:2]).prod(-1)[None])-inter;return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)

def main():
 OUT.mkdir(exist_ok=True);split=json.loads((c.ARCHIVE/'split_info.json').read_text());expected=read(PROJECT/'results/metrics.csv');combined=read(PROJECT/'results/combined_metrics.csv');stage={(q['scene'],q['variant'],int(q['frame']),int(q['track_id'])):q for q in read(PROJECT/'results/module_events.csv')}
 cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(PROJECT/'results/MOT17/trackers'),TRACKERS_TO_EVAL=METHODS,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});dataset=cls(cfg)
 events=[];allmatches={};alloutputs={};gts={};metrics_out=[];hashchecks={}
 for scene,info in split.items():
  gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)];gts[scene]=gt
  gtlookup={(int(q[0]),int(q[1])):q for q in gt}
  for method in METHODS:
   path=PROJECT/'results/MOT17/trackers'/method/'data'/(scene+'.txt');meta=json.loads(path.with_suffix('.json').read_text());assert c.m.study.sha256(path)==meta['prediction_sha256'];cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz');assert c.m.study.sha256(cache)==meta['cache_sha256'];hashchecks[scene+'/'+method]=True
   outputs=np.loadtxt(path,delimiter=',',ndmin=2);alloutputs[scene,method]=outputs
   data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(method,scene),'pedestrian');hits=[]
   metrics[0].observe_match=lambda f,t,g,ov,sw:hits.append(dict(frame=int(f),track_id=int(t),gt_id=int(g),IoU=float(ov),IDSW=bool(sw)))
   result=metrics[0].eval_sequence(data);ref=next(q for q in expected if q['sequence']==scene and q['variant']==method)
   for key,field in [('IDSW','IDSW'),('FP','CLR_FP'),('FN','CLR_FN'),('Frag','Frag')]:assert int(ref[key])==int(result[field])
   assert abs(float(ref['MOTA'])-100*result['MOTA'])<1e-8
   assert sum(q['IDSW'] for q in hits)==result['IDSW'];allmatches[scene,method]={(q['frame'],q['gt_id']):q for q in hits}
   by_track={(q['frame'],q['track_id']):q['gt_id'] for q in hits};lastgt={};lasttrack={};scene_events=[]
   for q in hits:
    frame,gid,tid=q['frame'],q['gt_id'],q['track_id'];previous=lastgt.get(gid);actual=bool(previous and previous['track_id']!=tid);assert actual==q['IDSW']
    if actual:
     assert previous['frame']<frame;gap=frame-previous['frame']-1;g=gtlookup[frame,gid];box=np.array([g[2],g[3],g[2]+g[4],g[3]+g[5]]);others=gt[(gt[:,0]==frame)&(gt[:,1]!=gid)];nearGT='';maxoverlap=0.;minnormdistance=''
     if len(others):
      bb=others[:,2:6].copy();np.add(others[:,2],others[:,4],out=bb[:,2]);np.add(others[:,3],others[:,5],out=bb[:,3]);ov=iou(box[None],bb)[0];maxoverlap=float(ov.max());dc=(bb[:,:2]+bb[:,2:])*.5;center=(box[:2]+box[2:])*.5;distance=np.linalg.norm(dc-center,axis=1)/max(g[5],1.);best=int(distance.argmin());minnormdistance=float(distance[best]);nearGT=int(others[best,1])
     selected=outputs[(outputs[:,0]==frame)&(outputs[:,1]==tid)];assert len(selected)==1;det_score=float(selected[0,6]);visibility=[float(gtlookup[f,gid][8]) for f in range(previous['frame'],frame+1) if (f,gid) in gtlookup]
     event=dict(sequence=scene,variant=method,frame=frame,original_frame=info['first_original_frame']+frame-1,gt_id=gid,previous_track_id=previous['track_id'],new_track_id=tid,previous_match_frame=previous['frame'],GT_unmatched_frames=gap,kind='consecutive_frame_switch' if gap==0 else 'switch_after_unmatched_gap',current_visibility=float(g[8]),min_visibility_since_previous_match=min(visibility),nearby_GT=nearGT,nearest_GT_center_distance_over_height=minnormdistance,max_other_GT_IoU=maxoverlap,near_other_person=bool(minnormdistance!='' and minnormdistance<.5),matching_stage=stage.get((scene,method,frame,tid),{}).get('stage','unknown'),association_IoU=stage.get((scene,method,frame,tid),{}).get('IoU',''),GT_present_frames_in_gap=sum((f,gid) in gtlookup for f in range(previous['frame']+1,frame)),GT_missing_frames_in_gap=sum((f,gid) not in gtlookup for f in range(previous['frame']+1,frame)),detection_score=det_score,new_track_previous_GT=lasttrack.get(tid,{}).get('gt_id',''),old_track_current_GT=by_track.get((frame,previous['track_id']),''),match_IoU=q['IoU'])
     events.append(event);scene_events.append(event)
    lastgt[gid]=q;lasttrack[tid]=q
   metrics_out.append(dict(sequence=scene,variant=method,IDSW=int(result['IDSW']),consecutive=sum(q['kind']=='consecutive_frame_switch' for q in scene_events),after_gap=sum(q['kind']=='switch_after_unmatched_gap' for q in scene_events),near_other_person=sum(q['near_other_person'] for q in scene_events),low_visibility_now=sum(q['current_visibility']<.3 for q in scene_events),**{key:ref[key] for key in ['FP','FN','Frag','IDF1','HOTA','MOTA']}));print(scene,method,'IDSW events verified',len(scene_events),flush=True)
 summary=[]
 for method in METHODS:
  rr=[q for q in events if q['variant']==method];ref=next(q for q in combined if q['variant']==method);assert len(rr)==int(ref['IDSW']);summary.append(dict(variant=method,IDSW=len(rr),consecutive=sum(q['kind']=='consecutive_frame_switch' for q in rr),after_gap=sum(q['kind']=='switch_after_unmatched_gap' for q in rr),near_other_person=sum(q['near_other_person'] for q in rr),low_visibility_now=sum(q['current_visibility']<.3 for q in rr),**{k:ref[k] for k in ['FP','FN','Frag','IDF1','HOTA','MOTA']}))
 save(OUT/'id_switch_events.csv',events);save(OUT/'per_scene_summary.csv',metrics_out);save(OUT/'combined_summary.csv',summary)
 # Diagnostic examples chosen post-hoc; not independent validation or causal evidence of crossing.
 chosen=[]
 def choose(method,comparison,category,require_stable=True):
  candidates=[]
  for q in events:
   if q['variant']!=method or q['current_visibility']<.3:continue
   h=allmatches[q['sequence'],comparison].get((q['frame'],q['gt_id']));before=allmatches[q['sequence'],comparison].get((q['previous_match_frame'],q['gt_id']))
   stable=bool(h and before and h['track_id']==before['track_id'])
   if require_stable and not stable:continue
   if any(v['sequence']==q['sequence'] and abs(v['frame']-q['frame'])<15 for v in chosen):continue
   candidates.append((q,h,stable))
  candidates.sort(key=lambda t:(not t[0]['near_other_person'],t[0]['GT_unmatched_frames']!=0,-t[0]['max_other_GT_IoU'],t[0]['sequence'],t[0]['frame']))
  if candidates:
   q,h,stable=candidates[0];q=dict(q,comparison=comparison,comparison_stable_across_endpoints=stable,category=category,case_id=f'case{len(chosen)+1:02d}');chosen.append(q)
 choose('A_iou_greedy','B_kalman_greedy','Kalman comparison')
 choose('B_kalman_greedy','C_kalman_hungarian','Assignment comparison')
 choose('C_kalman_hungarian','D_two_stage','Two-stage comparison')
 choose('D_two_stage','C_kalman_hungarian','Remaining failure',False)
 (OUT/'illustrated_cases.json').write_text(json.dumps(chosen,indent=2));illustrate(chosen,allmatches,alloutputs,gts,split);report(summary,events,chosen,metrics_out)
 c.m.study.save_json(OUT/'checks.json',dict(all28_prediction_cache_hashes_verified=hashchecks,all28_IDSW_counts_equal_archived_CLEAR=True,all_switch_events_reconstructed_from_last_GT_match=True,combined_counts_verified=True,total_switch_events=len(events),GT_only_offline=True,no_tracking_code_or_threshold_changes=True,no_new_detector_or_training=True,illustrations=len(chosen),near_person_flag_is_proximity_not_proven_crossing=True));c.m.verify_frozen_sources()

def illustrate(cases,matches,outputs,gts,split):
 import cv2
 from PIL import Image,ImageDraw,ImageFont
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
 for case in cases:
  scene=case['sequence'];info=split[scene];gt=gts[scene];gid=case['gt_id'];frames=list(dict.fromkeys([case['previous_match_frame'],case['frame'],min(case['frame']+3,info['validation_frames'])]));ids={gid}
  for key in ['nearby_GT','new_track_previous_GT','old_track_current_GT']:
   if case[key]!='':ids.add(int(case[key]))
  relevant=gt[np.isin(gt[:,0],frames)&np.isin(gt[:,1],list(ids))];bb=relevant[:,2:6].copy();np.add(relevant[:,2],relevant[:,4],out=bb[:,2]);np.add(relevant[:,3],relevant[:,5],out=bb[:,3]);left=max(0,int(bb[:,0].min()-60));top=max(0,int(bb[:,1].min()-70));right=min(info['width'],int(bb[:,2].max()+60));bottom=min(info['height'],int(bb[:,3].max()+70))
  canvas=Image.new('RGB',(1500,1120),'white');draw=ImageDraw.Draw(canvas);draw.text((15,10),f"{case['case_id']} | {scene} | GT{gid} | {case['category']}",font=font,fill='#173047');draw.text((15,40),f"{LABELS[case['variant']]}: T{case['previous_track_id']} -> T{case['new_track_id']} | original frame {case['original_frame']}",font=font,fill='#173047');draw.text((15,70),'Green: target GT | orange: nearby GT | magenta: matched tracker | cyan: previous tracker if elsewhere',font=font,fill='#173047')
  for row,method in enumerate([case['variant'],case['comparison']]):
   draw.text((15,110+row*500),LABELS[method]+' (tracker IDs are method-local)',font=font,fill='#137e78')
   for col,frame in enumerate(frames):
    original=info['first_original_frame']+frame-1;im=cv2.imread(str(Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg'));assert im is not None
    def box(b,color,label):
     x1,y1,x2,y2=map(int,b);cv2.rectangle(im,(x1,y1),(x2,y2),color,2);cv2.putText(im,label,(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    for g in gt[(gt[:,0]==frame)&np.isin(gt[:,1],list(ids))]:box([g[2],g[3],g[2]+g[4],g[3]+g[5]],(50,220,50) if int(g[1])==gid else (20,180,255),'GT'+str(int(g[1])))
    hit=matches[scene,method].get((frame,gid));label='unmatched'
    if hit:
     tid=hit['track_id'];p=outputs[scene,method];v=p[(p[:,0]==frame)&(p[:,1]==tid)][0];box([v[2],v[3],v[2]+v[4],v[3]+v[5]],(200,30,240),'T'+str(tid));label='T'+str(tid)
    if method==case['variant'] and frame>=case['frame']:
     p=outputs[scene,method];v=p[(p[:,0]==frame)&(p[:,1]==case['previous_track_id'])]
     if len(v):v=v[0];box([v[2],v[3],v[2]+v[4],v[3]+v[5]],(255,200,30),'old T'+str(case['previous_track_id']))
    crop=im[top:bottom,left:right];scale=min(480/crop.shape[1],430/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale);pic=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));x=col*500;y=145+row*500;draw.text((x+10,y),f'Local {frame} / original {original} | {label}',font=font,fill='#173047');canvas.paste(pic,(x+(500-pic.width)//2,y+30))
  canvas.save(OUT/(case['case_id']+'.png'))

def report(summary,events,cases,per_scene):
 lines=['OWN-MODULE A-D: ID SWITCH TEST','', 'Frozen same MOT YOLOX caches;7 previously inspected MOT17 half-validation windows /2652 frames. Offline GT evaluation, no new detection inference, training, tracking changes or threshold selection.',
 'IDSW definition: when a GT person matches a different tracker ID from its most recent earlier CLEAR match. Earlier match may be more than one frame ago. CLEAR evaluation prioritizes previous-frame continuity; a custom IoU-only GT lookup is NOT substituted for official matching.',
 'Every individual switch is reconstructed from last GT ownership and agrees with the evaluator flag. All28 per-scene IDSW/count rows and original prediction/cache hashes verified.',
 '', 'COMBINED: variant | IDSW | consecutive-frame switches | switches after unmatched gap | IDF1 | FN | FP']
 for q in summary:lines.append(' | '.join(str(q[k]) for k in ['variant','IDSW','consecutive','after_gap','IDF1','FN','FP']))
 lines+=['','OBSERVATIONS','A->B: Kalman reduces IDSW676->430, IDF1 improves75.935->78.004. B->C: global assignment reduces IDSW430->309, but IDF1 worsens78.004->76.905. C->D: low-score association reduces IDSW309->247 and FN10444->8767, while FP1859->3034 increases. These measured effects are conditional on this detector/split/implementation; not universal claims.',
 'Lower IDSW alone does not guarantee better identity continuity, so IDF1/FN/FP/Frag/HOTA are kept. Own Hungarian optimizes eligible cardinality then summed IoU, not true person identity or whole-video IDF1.',
 'Gap length means frames between GT matches, which can include GT absent/unannotated frames. It is not necessarily FN or occlusion; GT-present/missing counts are recorded per event. association_IoU is predicted/last track box versus detection (tracker decision). match_IoU is output box versus GT (evaluation). They are different quantities.',
 'Near-person flag: nearest other valid GT center distance / target GT height <.5 at switch. Descriptive proximity only, not proof that people crossed or caused the switch. Low visibility<.3 is not proof of complete occlusion. No cause is inferred from a count alone.',
 '', 'ILLUSTRATED POST-HOC EXAMPLES','The comparison model has the same GT matched to the same tracker ID at the two event endpoints when stable=True. It may have intermediate switches or misses; this is not an all-interval or causal guarantee. IDs are method-local; raw numerical equality across methods is meaningless. All images are actual video crops.']
 for q in cases:lines.append(f"{q['case_id']}: {q['sequence']}, GT{q['gt_id']}, original frame{q['original_frame']}, {q['variant']} T{q['previous_track_id']}->T{q['new_track_id']}, gap{q['GT_unmatched_frames']}, stage{q['matching_stage']}, associationIoU{q['association_IoU']}, box-GT-IoU{q['match_IoU']:.4f}, compare{q['comparison']}, stable at endpoints={q['comparison_stable_across_endpoints']}")
 lines+=['','မြန်မာလို ရှင်းလင်းချက်','IDSWဆိုတာ GTလူတစ်ဦးရဲ့ နောက်ဆုံးချိတ်ထားသော tracker IDကနေ အခြား IDသို့ ပြောင်းသွားခြင်းကို evaluatorသတ်မှတ်ချက်နဲ့ ရေတွက်ခြင်းပါ။ Detectionလွတ်ပြီး ပြန်တွေ့ချိန်မှာလည်း ပြောင်းနိုင်ပါတယ်။','IoUနဲ့ global assignmentက position/costအပေါ်မူတည်ပြီး ရွေးတာဖြစ်လို့ လူတူကြောင်း အာမမခံပါ။ ဒီရလဒ်မှာ Cသည် Bထက် IDSWနည်းသော်လည်း IDF1ကျပါတယ်။ ထို့ကြောင့် IDSWတစ်ခုတည်းနဲ့ ဆုံးဖြတ်လို့မရပါ။','ပုံတွေက post-hoc examplesဖြစ်ပြီး ဒီsceneများကို ယခင်က ကြည့်ထားပြီးဖြစ်လို့ independent validationဟုမခေါ်ပါ။']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
 os_plot(summary,per_scene)
 body='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Own tracker ID switch test</title><style>body{font-family:Arial,"Myanmar Sangam MN",sans-serif;background:#edf3f7;color:#173047;line-height:1.9}main{max-width:1300px;margin:25px auto;padding:30px;background:white;border-radius:18px}h1,h2{color:#147e78}.note{padding:18px;background:#edf7f3;border-left:5px solid #147e78}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;text-align:left;border-bottom:1px solid #dce5ec}.scroll{overflow:auto}img{width:100%;margin:15px 0}pre{white-space:pre-wrap;background:#f5f7fa;padding:18px;font-size:13px}a{color:#087e83}</style><main><h1>IoU က လူတူကြောင်း အာမမခံပါ — ID Switch Test</h1><p class="note">တူညီသော cached detectionsပေါ်က A–D tracking outputsကို GTနဲ့တိုက်ပြီး IDပြောင်းသော eventsအားလုံး ထုတ်ထားပါတယ်။ ဒီအဆင့်မှာ model/code/threshold မပြောင်းပါ။</p><h2>Combined results</h2><div class="scroll"><table><tr><th>Model</th><th>IDSW ↓</th><th>ဆက်တိုက် frameမှာပြောင်း</th><th>Unmatched gapနောက်ပြောင်း</th><th>IDF1 ↑</th><th>FN ↓</th><th>FP ↓</th></tr>'''
 for q in summary:body+='<tr>'+''.join('<td>'+str(v)+'</td>' for v in [LABELS[q['variant']],q['IDSW'],q['consecutive'],q['after_gap'],f"{float(q['IDF1']):.3f}",q['FN'],q['FP']])+'</tr>'
 body+='</table></div><p>IDSWကို နောက်ဆုံး GT matchက tracker IDနဲ့ နှိုင်းတွက်ပါတယ်။ ကြားမှာ detectionလွတ်သော framesရှိနိုင်ပါတယ်။ Assignmentကို IoU-only GT lookupနဲ့ အစားမထိုးဘဲ audited CLEAR evaluatorကို သုံးထားပါတယ်။</p><img src="id_switch_summary.png" alt="ID switch types and companion metrics"><h2>တွေ့ရှိချက်</h2><p>Kalmanထည့်လျှင် A→Bမှာ IDSWလျော့ပြီး IDF1တိုးပါတယ်။ Hungarianပြောင်းသည့် B→Cမှာ IDSWလျော့ပေမယ့် IDF1ကျပါတယ်။ Two-stageထည့်သည့် C→Dမှာ FNလျော့သော်လည်း FPတိုးပါတယ်။ Moduleတစ်ခုချင်း၏ အကျိုးနဲ့ trade-offကို တွဲရှင်းပြရပါမယ်။</p><h2>Actual frame examples</h2><p>အစိမ်းသည် target GTလူ၊ လိမ္မော်သည် အနီးရှိ GTလူ၊ magentaသည် target GTနဲ့ evaluatorက ချိတ်ထားသော tracker၊ cyanသည် အရင် tracker IDက အခြားနေရာတွင် outputရှိလျှင် ပြထားခြင်းပါ။ TrackIDသည် modelအလိုက်သီးခြားဖြစ်ပြီး နံပါတ်ကို တိုက်ရိုက်နှိုင်းလို့မရပါ။ “Stable”သည် eventရဲ့ endpointနှစ်ခုမှာ same IDဖြစ်ခြင်းကိုသာ ဆိုလိုပြီး ကြားကာလအားလုံး perfectဟု မဆိုလိုပါ။</p>'
 for q in cases:body+=f"<h2>{q['case_id']}: {html.escape(q['category'])}</h2><p>{q['sequence']} · GT{q['gt_id']} · Original frame {q['original_frame']}<br>{LABELS[q['variant']]}: T{q['previous_track_id']} → T{q['new_track_id']} · association IoU {q['association_IoU']} · box–GT IoU {q['match_IoU']:.3f} · stage {q['matching_stage']}<br>Comparison: {LABELS[q['comparison']]} · same ID at endpoints: {q['comparison_stable_across_endpoints']}</p><img src='{q['case_id']}.png' alt='Actual ID switch comparison'>"
 body+='<p>Near-person flagသည် အနီးကပ်ရှိမှု proxyသာဖြစ်ပြီး crossingက အကြောင်းရင်းဖြစ်ကြောင်း သက်သေမဟုတ်ပါ။ Datasetသည် ယခင်ကစစ်ထားသော MOT17 half-validation7 scenesဖြစ်ပြီး independent testမဟုတ်ပါ။</p><h2>Evidence files</h2><p><a href="id_switch_events.csv">Every ID switch event</a> · <a href="per_scene_summary.csv">Per-scene results</a> · <a href="combined_summary.csv">Combined results</a> · <a href="checks.json">Checks</a> · <a href="report.txt">Full report</a></p><pre>'+html.escape('\n'.join(lines))+'</pre></main></html>'
 (OUT/'report_my.html').write_text(body)

def os_plot(summary,per_scene):
 import os
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained');xx=np.arange(4);names=['A: IoU','B: +Kalman','C: Hungarian','D: +Low-score']
 axes[0].bar(xx,[q['consecutive'] for q in summary],label='Consecutive matched frames',color='#168b7a');axes[0].bar(xx,[q['after_gap'] for q in summary],bottom=[q['consecutive'] for q in summary],label='After unmatched GT gap',color='#8b77b5');axes[0].set_title('IDSW: all events verified');axes[0].legend(fontsize=8)
 for i,q in enumerate(summary):axes[0].text(i,q['IDSW']+8,str(q['IDSW']),ha='center')
 for ax,key,color in [(axes[1],'IDF1','#4d8dc0'),(axes[2],'FN','#c87864')]:
  vals=[float(q[key]) for q in summary];ax.bar(xx,vals,color=color);ax.set_title(key+(' (higher better)' if key=='IDF1' else ' (lower better)'));ax.set_ylim(0,max(vals)*1.15)
  for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,f'{v:.2f}' if key=='IDF1' else str(int(v)),ha='center')
 for ax in axes:ax.set_xticks(xx,names,rotation=15);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 fig.suptitle('Lower IDSW alone does not guarantee better whole-video identity tracking',fontsize=16,weight='bold');fig.savefig(OUT/'id_switch_summary.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()

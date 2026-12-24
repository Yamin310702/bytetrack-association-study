"""Verify pair-level audit and render exact photographic evidence for four cases."""
import csv,json,os
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def read(name):return list(csv.DictReader((OUT/name).open()))
def num(q,k):return int(q.get(k) or 0)
def select(rows,**kwargs):return next(q for q in rows if all(q[k]==str(v) for k,v in kwargs.items()))
allrows=read('all_recovery_identity_events.csv');wrong=read('cross_GT_recovery_events.csv');cases=read('selected_cases.csv');cf=read('counterfactual_metrics.csv');timeline=read('counterfactual_GT_timelines.csv')
assert len(allrows)==1458 and len(wrong)==83
for q in wrong:
 assert q['source_previous_GT'] and q['recovered_GT'] and q['source_previous_GT']!=q['recovered_GT']
counts=Counter((q['variant'],q['category']) for q in allrows);geometry=[]
methods=['gap1_iou','buffer_iou','buffer_Rnorm','buffer_maha']
lines=['WHICH TRACKS TAKE THE WRONG RECOVERY BOX?','',
 'Scope: all 1458 selected recovery observations across four treatments and seven previously inspected MOT17 half-validation windows. The same physical event may recur in several variants; 1458 are not unique people/events across variants.',
 'Every frame in all 28 scene/variant tracing replays exactly reproduces the saved treatment output. GT is read only for offline evaluator labels; no GT enters normal assignment.',
 '', 'DEFINITION',
 'Cross-GT owner change: chosen track T had last earlier CLEAR match to GT A, but the recovery export is now CLEAR-matched to a different GT B. This is an evaluator-observed identity ownership change. It is distinct from CLEAR FP, ignored export, unknown earlier ownership and unchanged GT ownership.',
 'Last CLEAR ownership is not a physical identity oracle; past assignment contamination and geometry ambiguity are possible. Recent matching count/purity and exact previous match frame are reported. Track IDs are local to scene AND variant.',
 '', 'variant | selected recoveries | same prior GT | cross-GT ownership changes | unanchored to GT | CLEAR FP | ignored']
for m in methods:
 v=Counter(q['category'] for q in allrows if q['variant']==m);total=sum(v.values());fp=sum(n for k,n in v.items() if k.startswith('FP_'))
 lines.append(f'{m} | {total} | {v["same_previous_GT"]} | {v["cross_GT_owner_change"]} | {v["unanchored_to_GT"]} | {fp} | {v["ignored_export"]}')
lines+=['', 'MAIN BUFFER-IOU TREATMENT: 28 CROSS-GT CHANGES',
 'Not every change is a competition between two distinct candidate tracks. The target GT previous owner may be the same chosen track from older contaminated history; no second track should be invented for such a case.']
buffer=[q for q in wrong if q['variant']=='buffer_iou']
counts_status=Counter('same_track_previously_owned_both_GTs' if q['target_previous_track_id']==q['chosen_track_id'] else q['target_track_status'] for q in buffer)
for status,n in counts_status.items():lines.append(f'{status}: {n}')
lines+=['', 'FOUR EXACT CASES (all source tracks last matched their source GT at their last observed frame; last five matches have source-GT purity 1.0)',
 'T = tracker ID; G = GT person ID. All examples use buffer_iou. Original frame numbers refer to the downloaded full sequence; validation frames start at 1.']
for q in cases:
 label=q['case'];source=q['source_previous_GT'];target=q['recovered_GT'];tid=q['chosen_track_id'];other=q['target_previous_track_id']
 lines+=['',f'Case {label}: {q["sequence"]}, original frame {q["original_frame"]} (local {q["frame"]})',
  f'T{tid}, previously G{source}, takes the box CLEAR-matched to G{target}. G{target} previous track is T{other}.',
  f'Chosen predicted IoU={float(q["selected_prediction_IoU"]):.4f}; previous target track predicted IoU={float(q["target_track_prediction_IoU"]):.4f}; missed observations={q["missed_frames"]}; detector score={float(q["score"]):.4f}.',
  f'T{other} status: {q["target_track_status"]}; eligible tracks for this box={q["competing_track_ids"]}.',
  f'Chosen Mahalanobis d2={float(q["selected_maha_d2"]):.4f}; target-prior-track d2={float(q["target_track_maha_d2"]):.4f}; nominal gate=5.9915.']
 gt_array=np.loadtxt(ROOT/'detector_pipeline_swap/results/common_gt'/q['sequence']/'gt/gt.txt',delimiter=',',ndmin=2)
 valid_frame=gt_array[(gt_array[:,0]==int(q['frame']))&(gt_array[:,6]!=0)&(gt_array[:,7]==1)]
 src=valid_frame[valid_frame[:,1]==int(source)];dst=valid_frame[valid_frame[:,1]==int(target)];gt_pair_iou=''
 if len(src) and len(dst):
  aa,bb=src[0,2:6],dst[0,2:6];wh=np.maximum(np.minimum(aa[:2]+aa[2:],bb[:2]+bb[2:])-np.maximum(aa[:2],bb[:2]),0);inter=float(np.prod(wh));gt_pair_iou=inter/(np.prod(aa[2:])+np.prod(bb[2:])-inter)
 geometry.append(dict(case=label,source_GT_present=bool(len(src)),source_target_GT_IoU=gt_pair_iou,detection_supported_GT_ids=q['nearby_GT_ids'],detection_GT_IoUs=q['nearby_GT_IoU']))
 lines.append('Detection geometric support GT IDs='+q['nearby_GT_ids']+'; corresponding IoUs='+q['nearby_GT_IoU']+'; source/target GT box IoU='+str(gt_pair_iou if gt_pair_iou!='' else 'source not annotated in this frame')+'.')
 for mode in ['unchanged','skip_update','ban_pair_reassign']:
  z=select(cf,case=label,mode=mode)
  event_tid=z['target_event_track'] or 'unmatched'
  lines.append(f'{mode}: target G{target} current track={event_tid}; whole-scene delta FP={num(z,"delta_FP"):+d}, FN={num(z,"delta_FN"):+d}, IDSW={num(z,"delta_IDSW"):+d}, IDF1={float(z["delta_IDF1"]):+.6f} points, HOTA={float(z["delta_HOTA"]):+.6f} points.')
  switches=[z for z in timeline if z['case']==label and z['mode']==mode and z['role']=='target' and z['IDSW']=='True']
  lines.append('Target GT ID switches in next 10-frame window: '+(', '.join('original '+z['original_frame']+' -> T'+z['matched_track_id'] for z in switches) if switches else 'none')+'.')
lines+=['', 'WHAT THE CASES SHOW',
 'A (T14/G49 vs T12/G48): both tracks are eligible. IoU favors the wrong-owner track (.7144 vs .6125). Banning just the wrong pair and rerunning the same assignment chooses T12; whole-scene IDSW -1, FN unchanged. The wrong pair also has LOWER Mahalanobis distance, so a distance gate cannot identify the correct person here.',
 'B (T49/G54 vs T14/G58): both tracks eligible; wrong-owner IoU .6145 vs .5595. Banning the wrong pair recovers G58 under T14 at that event, but whole-scene FP +2 and FN +1. A local identity correction is not automatically an overall improvement.',
 'C (T37/G48 takes G56, prior T30): T30 was already matched earlier this frame (currently assigned to G48). Recovery only sees T37 for this box. A recovery-stage two-candidate margin cannot address the earlier-stage assignment by itself.',
 'D (T9/G57 takes G61, prior T27): T27 predicted IoU .2637 fails the .50 recovery gate, while T9 IoU .7806 passes. The wrong recovery is the only eligible choice. Simply refusing it leaves the target unmatched at that frame.',
 'Geometry ambiguity matters: C has source/target GT box IoU .576; D has .7023. Their selected detection supports BOTH GT people at IoU>=.50. Treat C/D as evaluator-ownership/competition examples, not conclusive physical-person-switch evidence. B has source/target GT IoU 0, and its detection supports only target G58; A supports only target G48 (source G49 is no longer annotated at that frame).',
 'For C/D, the next-frame timeline must be inspected: skipping an identity-changing recovery can postpone a switch rather than remove the total IDSW. The full-scene scores above test that explicitly.',
 '', 'COUNTERFACTUAL PROTOCOL / LIMITS',
 'Each case has an unchanged control, skip_update (remove one accepted pair, hold other pairs fixed), and ban_pair_reassign (forbid one pair and rerun the same recovery assignment). Every replay is byte-exact before the event and first differs exactly at the selected event. All unchanged controls reproduce saved exports byte-for-byte.',
 'Cases were selected using GT labels, then fixed frame/track/box interventions were run. These are diagnostic oracles, not deployable rules or independent performance tests. No global algorithm has been improved by this experiment. Four full-scene counterfactuals overlap in data: do not sum their metric deltas.',
 '', 'မြန်မာလို ရှင်းလင်းချက်',
 'T က tracker ကပေးထားတဲ့ ID ပါ။ G က dataset ထဲက လူတစ်ယောက်ရဲ့ GT ID ပါ။ T14 နဲ့ G14 ဆိုတာ တစ်ခုတည်းမဟုတ်ပါ။',
 'ဥပမာ A — MOT17-05 ရဲ့ original frame 462 မှာ T14 ဟာ အရင်က G49 ကို လိုက်နေတာပါ။ ဒါပေမယ့် recovery လုပ်တဲ့အခါ G48 ရဲ့ box ကို ယူသွားပါတယ်။ G48 ရဲ့ ယခင် track T12 လည်း candidate ထဲမှာ ရှိပါတယ်။',
 'IoU က T14 အတွက် 0.7144၊ T12 အတွက် 0.6125 ဖြစ်လို့ algorithm က T14 ကို ရွေးသွားပါတယ်။ Box ပိုထပ်နေတာက လူတူတယ်လို့ အမြဲမဆိုလိုပါ။',
 'ဒီ pair တစ်ခုကိုသာ diagnostic အဖြစ် ပိတ်ပြီး assignment ပြန်တွက်တော့ G48 ကို T12 နဲ့ ပြန်ချိတ်နိုင်ပါတယ်။ Scene တစ်ခုလုံးမှာ IDSW ၁ ခုလျော့ပြီး FN မတိုးပါ။ ဒါက ဒီ event မှာ မှားရွေးခဲ့တဲ့ pair အတိအကျကို ဖော်ပြတဲ့ evidence ပါ။',
 'ဥပမာ B မှာလည်း event တစ်ခုအတွက် ID အဟောင်း ပြန်ရပေမယ့် နောက် frames တွေပါ စစ်ရင် FP နဲ့ FN တိုးပါတယ်။ ဒါကြောင့် ရွေးထားတဲ့ local case ကောင်းလာတာနဲ့ research model တစ်ခုလုံး ကောင်းလာပြီလို့ မပြောရပါ။',
 'ဥပမာ C မှာ target ရဲ့ ယခင် track ကို အစောပိုင်း matching က ယူသွားပြီးသားပါ။ ဥပမာ D မှာ target ရဲ့ ယခင် track က IoU gate မဖြတ်နိုင်ပါ။ ဒါကြောင့် wrong recovery အားလုံးကို “candidate နှစ်ခုအကြား မှားရွေးတာ” လို့ မရှင်းပြနိုင်ပါ။',
 'နောက်စမ်းသပ်ရမယ့် rule က GT ID ကိုသိပြီး ပိတ်တာမျိုး မဖြစ်ရပါ။ Candidate ambiguity၊ track history reliability နဲ့ အစောပိုင်း stage မှာ ယူထားတဲ့ boxes တို့ကို GT မသုံးဘဲ စစ်နိုင်တဲ့ စည်းမျဉ်းတစ်ခုကို သီးခြားထိန်းစမ်းဖို့ လိုပါတယ်။',
 '', 'FILES',
 'all_recovery_identity_events.csv: all 1458 selected observations, prior/current GT and competing tracks.',
 'cross_GT_track_pairs.csv: complete scene/variant track pair list.',
 'selected_cases.csv + case_A/B/C/D_evidence.png: exact selected frame evidence.',
 'counterfactual_metrics.csv: full-scene intervention metrics.',
 'counterfactual_GT_timelines.csv: next-ten-frame source/target identity history.',
 '', 'Reproduce from workspace:',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/recovery_identity_pairs/run.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/recovery_identity_pairs/counterfactual.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/recovery_identity_pairs/report.py']
(OUT/'report.txt').write_text('\n'.join(lines)+'\n')
with (OUT/'case_geometry_ambiguity.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(geometry[0]));writer.writeheader();writer.writerows(geometry)
# Exact GT/image overlays: original photos are only cropped/displayed; no generative edits.
split=json.loads((ROOT/'official_controlled_comparison_review/split_info.json').read_text())
for q in cases:
 scene=q['sequence'];info=split[scene];source=int(q['source_previous_GT']);target=int(q['recovered_GT']);prior=int(q['source_previous_match_frame']);current=int(q['frame'])
 gt=np.loadtxt(ROOT/'detector_pipeline_swap/results/common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
 frames=[prior,current];originals=[info['first_original_frame']+f-1 for f in frames];pictures=[];regions=[]
 for f,original in zip(frames,originals):
  file=Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg';photo=cv2.imread(str(file));assert photo is not None,file;pictures.append(cv2.cvtColor(photo,cv2.COLOR_BGR2RGB))
  for gid in [source,target]:
   rows=gt[(gt[:,0]==f)&(gt[:,1]==gid)]
   for v in rows:regions.append([v[2],v[3],v[2]+v[4],v[3]+v[5]])
 regions.append([float(q[k]) for k in ['x1','y1','x2','y2']]);reg=np.array(regions);left=max(0,reg[:,0].min()-65);right=min(pictures[0].shape[1],reg[:,2].max()+65);top=max(0,reg[:,1].min()-65);bottom=min(pictures[0].shape[0],reg[:,3].max()+65)
 fig,axes=plt.subplots(1,2,figsize=(12,5.6),layout='constrained')
 for ax,photo,f,original in zip(axes,pictures,frames,originals):
  ax.imshow(photo)
  for gid,color in [(source,'#43A5FF'),(target,'#22DB9B')]:
   for v in gt[(gt[:,0]==f)&(gt[:,1]==gid)]:
    ax.add_patch(Rectangle((v[2],v[3]),v[4],v[5],fill=False,color=color,lw=2.5))
    label_y=v[3]+v[5]+14 if gid==source else v[3]-4
    ax.text(v[2],label_y,f'GT {gid}',color=color,fontsize=11,weight='bold',bbox=dict(facecolor='black',alpha=.65,pad=2))
  if f==current:
   x1,y1,x2,y2=[float(q[k]) for k in ['x1','y1','x2','y2']];ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color='#FF5475',lw=2.3,ls='--'));ax.text(x1,y2+12,'Accepted T'+q['chosen_track_id'],color='#FF5475',weight='bold',bbox=dict(facecolor='black',alpha=.7,pad=2))
  ax.set(xlim=(left,right),ylim=(bottom,top),title=f'Original frame {original}'+(' — last source-GT match' if f==prior else ' — recovery update'));ax.set_axis_off()
 fig.suptitle(f'Case {q["case"]} · {scene}: T{q["chosen_track_id"]} (previous GT {source}) takes GT {target}\nGT {target} previous track: T{q["target_previous_track_id"]}',fontsize=15,weight='bold')
 fig.savefig(OUT/f'case_{q["case"]}_evidence.png',dpi=170);plt.close(fig)
checks=json.loads((OUT/'checks.json').read_text());checks.update(ownership_categories_verified=True,counterfactuals_and_four_image_cases=True)
(OUT/'report_checks.json').write_text(json.dumps(checks,indent=2))
print('PASS: all recovery observations partitioned; four evidence figures and bilingual report written.')

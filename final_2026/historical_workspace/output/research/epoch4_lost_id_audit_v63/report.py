from pathlib import Path
import json,gzip,collections,html,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v63')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
LABELS={
 'no_previous_native_matched_ID':('No prior evaluated ID','ဤ analysis window အတွင်း အရင်က မှန်မှန် match ဖြစ်ဖူးသော ID မရှိ'),
 'low_score_gap_scope_exceeded':('Low-score gap > 4','Low-score recovery အတွက် ပျောက်ခဲ့သော frames 4 ထက်များ'),
 'matching_IoU_gate':('IoU gate rejects pair','ID အဟောင်း၏ predicted box နှင့် detection IoU gate မဖြတ်'),
 'expired_or_removed':('ID already removed','Track ကို lifecycle က ဖျက်ပြီး ဖြစ်နေ'),
 'learned_nonpositive_reward':('Learned net reward ≤ 0','IoU gate ဖြတ်သော်လည်း learned net reward ≤ 0'),
 'positive_edge_assignment_competition':('Positive pair loses assignment','ချိတ်နိုင်သော positive pair ရှိသော်လည်း one-to-one assignment ပြိုင်ဆိုင်မှု'),
 'source_used_in_earlier_stage':('ID used in earlier stage','ID အဟောင်းကို အရင် matching stage မှာ အခြား box နှင့် ချိတ်ထားပြီး'),
 'no_previous_ID':('No prior ID','အရင် native match ID မရှိ'),
 'retained_lost':('Retained, lost','ID ကို သိမ်းထားဆဲဖြစ်ပြီး lost ဖြစ်နေ'),
 'last_matched_other_person':('Later matched another GT','ဒီလူနဲ့ match ဖြစ်ဖူးပေမယ့် နောက်ဆုံး match က တခြား GT လူဖြစ်နေ'),
 'retained_previously_tracked':('Retained, seen last frame','ID ရှိနေပြီး အရင် frame မှာ observation ရခဲ့'),
 'strict_same_person':('Strict past source agreement','နောက်ဆုံး observations နှစ်ခုနှင့် gallery ၏ GT owner တူ'),
 'uncertain_owner':('Past source uncertain','နောက်ဆုံး observations/gallery ၏ owner ကို မအတည်ပြုနိုင်'),
 'conflicting_owner':('Past source conflict','နောက်ဆုံး observations/gallery မှ တခြား GT owner အထောက်အထား ရှိ'),
 'not_applicable':('No source','source မရှိ')}
def name(k):return LABELS.get(k,(k,k))[0]
def table(counts,den):
 h='<div class="scroll"><table><tr><th>အကြောင်းအရာ</th><th>သုံး seeds ပေါင်း</th><th>အချိုး</th></tr>'
 for k,v in sorted(counts.items(),key=lambda kv:-kv[1]):h+=f'<tr><td>{html.escape(LABELS.get(k,(k,k))[1])}<small>{html.escape(k)}</small></td><td>{v:,}</td><td>{v/den*100:.1f}%</td></tr>'
 return h+'</table></div>'
def main():
 s=json.loads((OUT/'summary.json').read_text());p=json.loads((OUT/'plan.json').read_text());checks=json.loads((OUT/'replay_checks.json').read_text());records=[json.loads(x) for x in gzip.open(OUT/'FN_lost_ID_cases.jsonl.gz','rt')];clean=[r for r in records if r['coverage']=='clean_useful_detection_present'];strictlost=[r for r in clean if r.get('primary_evidence')=='strict_same_person' and r.get('primary_source_status')=='retained_lost'];strictcounts=dict(collections.Counter(r['rejection'] for r in strictlost));assert len(strictlost)==54
 overview=s['subsets']['all_clean'];fig,axes=plt.subplots(1,2,figsize=(14,5.7),layout='constrained')
 for ax,counts,title,col in [(axes[0],overview['rejections'],'All clean-supported FN · 1,834 cases','#547b96'),(axes[1],strictcounts,'Strict evidence + retained lost ID · 54 cases','#16877f')]:
  kv=sorted(counts.items(),key=lambda kv:-kv[1]);ax.barh(range(len(kv)),[v for k,v in kv],color=col);ax.set_yticks(range(len(kv)),[name(k) for k,v in kv],fontsize=9);ax.invert_yaxis();ax.set_title(title,fontsize=12);ax.set_xlim(0,max(v for k,v in kv)*1.16);ax.set_xlabel('FN person-frames across 3 seeds');ax.spines[['top','right']].set_visible(False)
  for i,(k,v) in enumerate(kv):ax.text(v+max(v for k,v in kv)*.015,i,str(v),va='center',fontsize=10)
 fig.suptitle('Epoch4 FN + lost-ID rejection audit\nSame frozen predictions / own V31 tracker · 636 reused development frames per seed',fontsize=13);fig.savefig(OUT/'rejection_overview.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(12,5.5),layout='constrained');gaps=s['gap_rejections'];keys=[k for k in overview['rejections'] if k!='no_previous_native_matched_ID'];bottom=np.zeros(6);cols=['#cfaa61','#6b92b0','#b98480','#9885b0','#178e87','#5d6b77']
 for k,col in zip(keys,cols):
  vv=np.array([r.get(k,0) for r in gaps[:6]]);ax.bar(range(6),vv,bottom=bottom,label=name(k),color=col);bottom+=vv
 ax.set_xticks(range(6),[r['gap'] for r in gaps[:6]]);ax.set_xlabel('Missing observation frames = current − source last observed − 1');ax.set_ylabel('FN person-frames · 3 seeds');ax.set_title('838 clean-supported FN with a past evaluated ID\nGap 0 means observed last frame; not an occlusion event count');ax.legend(fontsize=8,ncol=2);fig.savefig(OUT/'gap_rejections.png',dpi=160);plt.close(fig)
 # Deterministic illustrations, never used to tune policies.
 examples=[]
 for cat in ['matching_IoU_gate','low_score_gap_scope_exceeded','learned_nonpositive_reward','source_used_in_earlier_stage']:
  rr=[r for r in (strictlost if cat!='source_used_in_earlier_stage' else clean) if r['rejection']==cat and r.get('primary_evidence')=='strict_same_person']
  if not rr:continue
  rr=sorted(rr,key=lambda r:(r['sequence'],r['original_frame'],r['gt_id'],r['seed']));r=rr[len(rr)//2];src=r['primary_source'];route=src.get('primary_route',{});entry=next(e for e in p['inputs'] if e['seed']==r['seed'] and e['sequence']==r['sequence']);first=entry['info']['first_original_frame'];sf=src['last_observation_frame'];orig_source=first+sf-1
  boxes_now=[('Current GT',r['GT_box'],'#13a988'),('Useful detection',route.get('box',r['clean_detections'][0]['box']),'#d89829')]
  if src.get('prediction') is not None:boxes_now.append(('Old-ID KF prediction',src['prediction'],'#9272bc'))
  if route.get('selected_detection_box') is not None:boxes_now.append(('Box actually selected',route['selected_detection_box'],'#cf586e'))
  fig,axs=plt.subplots(1,2,figsize=(12,5.6),layout='constrained')
  for ax,orig,boxes,title in [(axs[0],orig_source,[('Last observed box',src['source_box'],'#16877f')],f'Past: original frame {orig_source} · T{src["track_id"]}'),(axs[1],r['original_frame'],boxes_now,f'FN: original frame {r["original_frame"]} · GT {r["gt_id"]}')]:
   path=Path('/Users/yaminmyataung/Downloads/MOT17/train')/r['sequence']/'img1'/f'{orig:06d}.jpg';im=np.asarray(Image.open(path).convert('RGB'));hh,ww=im.shape[:2];bb=np.asarray([b for _,b,_ in boxes]);x0=max(0,int(bb[:,0].min())-100);x1=min(ww,int(bb[:,2].max())+100);y0=max(0,int(bb[:,1].min())-80);y1=min(hh,int(bb[:,3].max())+80);ax.imshow(im[y0:y1,x0:x1],extent=[x0,x1,y1,y0]);handles=[]
   for label,b,col in boxes:
    patch=Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=col,lw=2,label=label);ax.add_patch(patch);handles.append(patch)
   ax.legend(handles=handles,fontsize=8,loc='upper left');ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.axis('off');ax.set_title(title,fontsize=11)
  fig.suptitle(f'{name(cat)} · {r["sequence"]} · seed {r["seed"]}\nMissing frames: {src["missing_observations"]}; source evidence: {src["source_evidence"]}',fontsize=12);f=f'example_{cat}.png';fig.savefig(OUT/f,dpi=145);plt.close(fig)
  examples.append(dict(file=f,seed=r['seed'],sequence=r['sequence'],gt_id=r['gt_id'],frame=r['frame'],original_frame=r['original_frame'],source_track=src['track_id'],source_original_frame=orig_source,rejection=cat,missing_observations=src['missing_observations'],source_evidence=src['source_evidence'],route=route))
 (OUT/'examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False))
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Epoch4 FN + Lost-ID audit</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#253e4a;margin:0}main{max-width:1120px;margin:auto;padding:32px;background:white}h1{font-size:30px}h2{margin-top:36px}img{width:100%;margin:16px 0}.box{padding:20px;background:#e5f3ed;border-left:5px solid #16877f}.warn{background:#fff2e2;border-color:#c29652}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #dce5e9;text-align:left;padding:12px}th{background:#edf3f6}small{display:block;color:#678;font:12px Arial}pre{background:#f0f5f7;padding:20px;overflow:auto;line-height:1.8}a{color:#087e84}</style><main><p>2026-12-13 · V63 · Development diagnosis</p><h1>Epoch 4 မှာ box ရှိပေမယ့် ID အဟောင်းနှင့် ဘာကြောင့် မချိတ်နိုင်သလဲ?</h1><div class="box"><b>အဓိကအဖြေ</b><p>Model ကို ပြောင်းခြင်းမရှိဘဲ actual matching / lifecycle ကို trace လုပ်ထားသည်။ သေချာအသုံးဝင်သော detection box ရှိသည့် FN 1,834 ခုတွင် အရင် evaluated ID ရှိတာ 838 ခုဖြစ်သည်။ ထို ID အားလုံးက ပြန်ချိတ်ရန် သင့်လျော်သည်ဟု မဆိုနိုင်ပါ။ Lost ဖြစ်နေဆဲနှင့် past identity အထောက်အထား ခိုင်မာသည့် အုပ်စုတွင် 54 ခုသာ ရှိပြီး IoU gate 37၊ gap limit 15၊ learned score 2 ဟု ခွဲတွေ့သည်။</p></div><p>အောက်က counts အားလုံးသည် <b>seed သုံးခုလုံးပေါင်း FN person-frames</b> ဖြစ်သည်။ Unique လူအရေအတွက်၊ independent trials သို့မဟုတ် ပြန်ရနိုင်မည့် FN အရေအတွက် မဟုတ်ပါ။</p>
<h2>၁။ FN အားလုံးမှ ဘယ်အုပ်စုကို စစ်သလဲ?</h2><pre>Epoch4 FN: 8,159
  ├─ GT နှင့် IoU ≥0.5 normal box မရှိ: 4,077
  ├─ IoU ≥0.5 box ရှိသော်လည်း crop / owner မသေချာ: 2,248
  └─ Conservative clean useful box ရှိ: 1,834
       ├─ ဤ window အတွင်း အရင် native-matched ID မရှိ: 996
       └─ အရင် native-matched ID ရှိ: 838
            └─ Most-recent source က retained lost ဖြစ်ပြီး
               နောက်ဆုံး boxes နှစ်ခု + gallery owner တူ: 54</pre><p>“အရင် match ID မရှိ” ဆိုသည်မှာ track တစ်ခုမှ မရှိဖူး၊ လူအသစ်သာဖြစ်သည်ဟု မဆိုပါ။ Tentative track ရှိနိုင်သကဲ့သို့ window မစမီ history ကိုလည်း မသိပါ။ Detector floor 0.10 နှင့် GT IoU 0.50 ကို မူလ audit အတိုင်း သုံးသည်။ Clean box သတ်မှတ်ချက်မှာ valid marked pedestrian တစ်ဦးတည်းနှင့် IoU ≥0.50၊ ignored overlap မရှိ၊ သိသာသော mixed-person crop မဖြစ်ရခြင်းဖြစ်သည်။</p>
<h2>၂။ ID အဟောင်းက ဘယ်အခြေအနေမှာ ရှိနေလဲ?</h2>'''+table(overview['source_status'],1834)+'''<p>တစ်ဦးတည်းအတွက် အရင် ID များစွာ ရှိပါက နောက်ဆုံးမှန်ကန်စွာ CLEAR match ဖြစ်ဖူးသော ID ကို primary source အဖြစ် သတ်မှတ်ထားသည်။ အခြား IDs အားလုံးကို detailed JSON တွင် ဆက်ထိန်းထားသည်။ “Later matched another GT” ဆိုတာ နောက်ဆုံး native match က target GT မဟုတ်တော့ခြင်းဖြစ်ပြီး ရည်ရွယ်ထားသော ID သို့ အတင်းပြန်ချိတ်ရမည့် အထောက်အထား မဟုတ်ပါ။</p>
<h2>၃။ ဘယ်အဆင့်က ချိတ်ခြင်းကို တားထားသလဲ?</h2>'''+table(overview['rejections'],1834)+'''<img src="rejection_overview.png" alt="Rejection reasons and strict lost cohort"><p>Actual stage order သည် confirmed high → active confirmed low → lost low recovery → tentative high confirmation → high-score births ဖြစ်သည်။ High score ≥0.60၊ low 0.10–0.60၊ high IoU ≥0.30၊ low/recovery IoU ≥0.50၊ low recovery missing gap ≤4 ဖြစ်သည်။ Source removed counts နှင့် source-status table သည် သတ်မှတ်ချက်နှစ်မျိုးဖြစ်သည်—track တစ်ခုက removed ဖြစ်ပြီး နောက်ဆုံး GT match က တခြားလူလည်း ဖြစ်နိုင်သည်။</p>
<h2>၄။ အထောက်အထား ခိုင်မာသော lost-ID အုပ်စု</h2>'''+table(strictcounts,54)+'''<p><b>37 IoU gate:</b> သင့်လျော်သော box ရှိပြီး ID အဟောင်းလည်း ရှိသော်လည်း KF predicted box နှင့် overlap မလုံလောက်၍ matching network ၏ eligible candidate မဖြစ်လာပါ။ ဒီလို box ကို network ထပ် train လုပ်ရုံဖြင့် လက်ရှိ hard gate ကို ကျော်မရပါ။</p><p><b>15 gap limit:</b> Low-score box ဖြစ်ပြီး missing observations 4 frames ထက်များသောကြောင့် recovery pool ထဲ source ကို မထည့်ပါ။ High-score box အတွက် ဒီ low-score gap restriction တူတူ မသုံးပါ။</p><p><b>2 learned rejection:</b> IoU gate ကို ဖြတ်ပြီးသား pair ဖြစ်သော်လည်း net reward = appearance prior + pair correction − no-match score ≤0 ဖြစ်၍ unmatched ကို ရွေးထားသည်။ နှစ်ခုလုံးသည် false rejection ဖြစ်ကြောင်း/ဖွင့်ပေးလျှင် safe recovery ဖြစ်ကြောင်း counterfactual test မလုပ်ရသေးပါ။</p><p>ဒီ 54 ခုသည် strict primary historical source အုပ်စုဖြစ်သည်။ အရင် V61 ၏ 126 verified-source cases သည် “မည်သည့် live source မဆို” ကို ရှာပြီး tentative/active အပါအဝင် route ရွေးသည့် သတ်မှတ်ချက်ဖြစ်၍ ကိန်းနှစ်ခုကို တိုက်ရိုက် မနှိုင်းယှဉ်သင့်ပါ။</p>
<h2>၅။ Gap ရှည်လာလျှင် ဘာပြောင်းသလဲ?</h2><img src="gap_rejections.png" alt="Rejection reasons by missing observation gap"><p>Gap = လက်ရှိ frame − source ၏ နောက်ဆုံး observation frame − 1 ဖြစ်သည်။ Gap 0 ဆိုတာ အရင် frame မှာ observation ရထားခြင်းဖြစ်ပြီး lost recovery မဟုတ်ပါ။ “နောက်ဆုံး correct GT match မှ ကြာချိန်” ကို JSON ထဲတွင် သီးခြားသိမ်းထားသည်။ Observation ပျောက်ခြင်းတိုင်းကို physical occlusion ဟု မသတ်မှတ်ပါ။ GT absence နှင့် low visibility context ကိုလည်း သိမ်းထားသော်လည်း occlusion event label အဖြစ် မသုံးထားပါ။</p>
<h2>၆။ ဘယ် track နှင့် ဘယ် box မချိတ်နိုင်သလဲ? ပုံဥပမာများ</h2>'''
 for e in examples:
  q=e['route'];h+=f'<h3>{html.escape(name(e["rejection"]))}</h3><img src="{e["file"]}" alt="Past source and current rejected match"><p>{e["sequence"]} · seed {e["seed"]} · GT {e["gt_id"]} · source T{e["source_track"]} · original frame {e["original_frame"]} · missing frames {e["missing_observations"]}.</p>'
  if 'track_detection_IoU' in q:h+=f'<p>Prediction–detection IoU = {q["track_detection_IoU"]:.4f}; လိုအပ်သော minimum = {q["minimum"]:.2f}.</p>'
  if 'reward' in q:h+=f'<p>Net reward = {q["prior"]:.4f} + ({q["pair_correction"]:.4f}) − ({q["no_match_score"]:.4f}) = {q["reward"]:.4f}.</p>'
  if q.get('selected_det_index') is not None:h+=f'<p>Source က အမှန်တကယ်ရွေးထားသော detection index = {q["selected_det_index"]}; selected box ၏ conservative GT owner = {q.get("selected_detection_owner")}. Unknown owner ကို wrong-person match ဟု မသတ်မှတ်ပါ။</p>'
 h+='''<h2>၇။ နောက်တစ်ဆင့်အတွက် အဓိပ္ပာယ်</h2><ol><li><b>လက်ရှိ Epoch 4 ကို ဆက်ထားပါ။</b> ဒီ audit က model performance အသစ် မဟုတ်ပါ။</li><li><b>Gate / eligibility အဆင့်နှင့် learned decision ကို ခွဲပါ။</b> True match ကို hard IoU gate သို့မဟုတ် gap pool က ပိတ်ထားလျှင် MLP training တစ်ခုတည်း မလုံလောက်ပါ။</li><li><b>Training scenes မှာ candidate-generation + learned re-link အတွက် positive / hard-negative ဥပမာများ စုပါ။</b> “ID အဟောင်းတစ်ခုနှင့် ပြန်ချိတ် / ဆက်စောင့်” ကို appearance၊ motion uncertainty၊ gap နှင့် rival candidates ပါဝင်စေပြီး သင်ယူနိုင်သည်။ Existing full training set ကို ထိန်းထားပါ။</li><li><b>Gate ကို အားလုံးဖွင့်ခြင်း၊ ID အသစ်ကို အားလုံးပေးခြင်း မလုပ်ပါနှင့်။</b> 197 cases ၏ primary old ID သည် နောက်ဆုံးမှာ တခြား GT လူနှင့် match ဖြစ်နေပြီး uncertain source များလည်း ရှိသည်။ ၎င်းတို့သည် hard-negative mining လိုအပ်ကြောင်း ပြသသော်လည်း ဒီ validation examples ကို training ထဲ မထည့်ပါနှင့်။</li><li><b>Paired full-sequence test:</b> FN လျော့၊ seed တစ်ခုစီတွင် IDSW မတိုး၊ IDF1/HOTA မကျခြင်းကို မူလ epoch4 နှင့် နှိုင်းယှဉ်ပါ။ Rules/model ကို ရွေးပြီးမှ untouched labeled data တွင် စစ်ရမည်။ ယခု 09/13 နှင့် ယခင်ကြည့်ပြီးသား dataset များကို independent test ဟု မခေါ်ပါနှင့်။</li></ol>
<div class="box warn"><b>Professor ကို ပြောနိုင်သော အနှစ်ချုပ်</b><p>“Useful detection ရှိသည့် FN တွေကို ID history နှင့် ချိတ်စစ်ခဲ့ပါတယ်။ အရင် ID ရှိတာနဲ့ safe recovery လုပ်လို့ရတာ မတူပါဘူး။ Identity evidence ခိုင်မာပြီး lost ဖြစ်နေဆဲ 54 person-frame cases မှာ အများစုကို IoU gate နဲ့ gap eligibility က ပိတ်ထားတာဖြစ်ပြီး learned score တစ်ခုတည်းရဲ့ ပြဿနာ မဟုတ်ပါဘူး။ ဒါကြောင့် နောက် model မှာ candidate generation နဲ့ learned re-link ကို ခွဲစမ်းဖို့ လိုပါတယ်။”</p></div>
<h2>၈။ Verification နှင့် scope</h2><p>09/13 windows 636 frames × 3 seeds = 1,908 frame replays။ Original tracker နှင့် traced tracker outputs တူပြီး archived epoch4 prediction files နှင့် seed/scene ခြောက်ခုလုံး byte-exact ဖြစ်သည်။ Model weights မပြောင်းထားပါ။ Native XYWH → XYXY conversion နှင့် FN reference ကို verified V61 မှ ယူထားပြီး 8,159 rows ကို တစ်ခုချင်း identity key ဖြင့် ပြန်ချိတ်ထားသည်။ Historical CLEAR matches သည် current frame ထက်စောမှသာ source history ထဲ ရှိသည်။ GT owner labels ကို offline diagnosis အတွက်သာ သုံးသည်။</p><p>Descriptive audit ဖြစ်သဖြင့် rejection count တစ်ခုကို ဖြေရှင်းလိုက်လျှင် FN အဲဒီလောက် လျော့မည်ဟု မဆိုပါ။ One-to-one competition နှင့် နောက် frames ၏ state ပြောင်းနိုင်ခြင်းကြောင့် full replay intervention လိုအပ်သည်။ Confidence interval သို့မဟုတ် significance ကို ဤ counts မှ မတွက်ထားပါ။</p><ul><li><a href="summary.json">Summary / per-seed / per-scene / gap counts</a> · <a href="FN_lost_ID_cases.csv">All FN cases CSV</a> · <a href="FN_lost_ID_cases.jsonl.gz">All historical source routes JSONL (gzip)</a></li><li><a href="examples.json">Exact example records</a> · <a href="replay_checks.json">Six exact replay checks</a> · <a href="plan.json">Locked audit definitions and hashes</a></li><li><a href="../../epoch4_fn_audit_v61/results/report_my.html">Original FN coverage audit</a> · <a href="../../pending_tracklets_v62/results/report_my.html">Pending-tracklet intervention results</a></li></ul></main></html>'''
 (OUT/'report_my.html').write_text(h);print('Report created; strict lost:',strictcounts)
if __name__=='__main__':main()

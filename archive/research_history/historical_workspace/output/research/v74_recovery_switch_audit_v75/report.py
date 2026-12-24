from boot import *
import os,csv,collections,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v75')
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

def table(rows,keys):
 def fmt(v):return f'{v:.4f}' if isinstance(v,float) else html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r.get(k,''))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'

def main():
 p=c.verify();metrics=read(OUT/'metrics.csv');hits=read(OUT/'CLEAR_matches.csv');events=json.loads((OUT/'events.json').read_text());actions=json.loads((OUT/'actions.json').read_text());details=json.loads((OUT/'stage_detail.json').read_text());switches=[]
 for name in [r['case'] for r in metrics]:
  hist={}
  for h in [r for r in hits if r['case']==name]:
   g=int(h['GT']);prev=hist.get(g)
   if h['IDSW']=='True':
    assert prev is not None
    switches.append(dict(case=name,sequence=h['sequence'],frame=int(h['frame']),original_frame=int(h['original_frame']),GT=g,track_id=int(h['track_id']),previous_track=int(prev['track_id']),previous_matched_frame=int(prev['frame']),previous_original_frame=int(prev['original_frame']),unmatched_gap=int(h['frame'])-int(prev['frame'])-1))
   hist[g]=h
 extra=[];avoided=[]
 for seq in p['comparison_scenes']:
  aa=[r for r in switches if r['case']==seq[6:8]+'_V74'];bb=[r for r in switches if r['case']==seq[6:8]+'_V71'];aset={(r['frame'],r['GT']) for r in aa};bset={(r['frame'],r['GT']) for r in bb};extra.extend(r for r in aa if (r['frame'],r['GT']) not in bset);avoided.extend(r for r in bb if (r['frame'],r['GT']) not in aset)
 assert {(r['frame'],r['GT']) for r in extra}=={(13,155),(73,65)} and not avoided
 base13=next(r for r in metrics if r['case']=='13_V74');causal=[]
 for a in [r for r in actions if r['case'] in ['09_V74','13_V74']]:
  case=a['sequence'][6:8]+f"_skip_f{a['frame']}";row=next(r for r in metrics if r['case']==case);base=next(r for r in metrics if r['case']==a['case']);remaining={(r['frame'],r['GT']) for r in switches if r['case']==case}
  causal.append(dict(sequence=a['sequence'],recovery_original_frame=a['original_frame'],recovery_local_frame=a['frame'],original_track=a['track_id'],source_kind='confirmed' if a['confirmed'] else 'tentative',safe_score=a['safe_score'],risk_score=a['risk_score'],predicted_IoU=a['features']['IoU'],cosine=a['features']['EMA_cosine'],det_score=a['det_score'],skip_case=case,**{k+'_delta_skipping_vs_V74':float(row[k])-float(base[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']},extra_switches_removed=[(r['original_frame'],r['GT']) for r in extra if (r['frame'],r['GT']) not in remaining]))
 joint=next(r for r in metrics if r['case']=='13_skip_f3_f73');assert int(joint['IDSW'])==34
 bset={(r['frame'],r['GT']) for r in switches if r['case']=='13_V71'};jset={(r['frame'],r['GT']) for r in switches if r['case']=='13_skip_f3_f73'};assert jset==bset
 c.write(OUT/'switch_events.csv',switches);c.write(OUT/'additional_switches.csv',extra);c.write(OUT/'recovery_attribution.csv',causal)
 c.save(OUT/'summary.json',dict(seed=SEED,extra_switches=extra,avoided_switches=avoided,attribution=causal,joint_skip_switch_event_set_matches_V71=True,conclusions=['Both extra events occur in scene13; scene09 has no metric change.','Both causal actions confirm tentative tracks with low-score boxes, not retained-lost-ID re-links.','Local3/original379 confirms T5; GT155 has T5 at3–5, then T18 at13: delayed new switch. Strict source/target identity ambiguous.','Local73/original449 confirms T95 using a clean same-person65 pair. Previous native65 ID wasT14 at40; T14 mostly belongs to142. This adds a native IDSW even though the current source-target identity is correct.','Skipping both removes exactly the two extra events, not merely two counts; this is a post-hoc diagnostic, not a tuned deployable policy.'],no_training_or_tuning=True,no_V67_access=True,comparison_reused_development_not_independent=True))
 # Scientific figures use native event logs and original images, not generated imagery.
 fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained');sel=[next(r for r in metrics if r['case']==case) for case in ['13_V71','13_V74','13_skip_f3','13_skip_f73','13_skip_f3_f73']];labels=['V71','V74','Skip379','Skip449','Skip both']
 for ax,key in zip(axes,['IDSW','FN','Frag']):
  vals=[int(r[key]) for r in sel];ax.bar(labels,vals,color=['#768ba1','#c36b7e','#d6ac66','#d6ac66','#298c83']);ax.set_title(key+' ↓');ax.tick_params(axis='x',labelrotation=25);ax.set_ylim(0,max(vals)*1.17)
  for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,str(v),ha='center')
 fig.suptitle('V75 · Causal audit of V74 seed2 · MOT17-13 development window\nFrame-specific removals are post-hoc diagnostics, not a deployable policy',fontsize=12);fig.savefig(OUT/'causal_comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(2,1,figsize=(12,6),layout='constrained')
 for ax,g,lim in zip(axes,[155,65],[(377,397),(400,460)]):
  for y,case,col in [(1,'13_V71','#7187a1'),(0,'13_V74','#b95e79')]:
   hh=[r for r in hits if r['case']==case and int(r['GT'])==g and lim[0]<=int(r['original_frame'])<=lim[1]]
   for h in hh:
    f=int(h['original_frame']);sw=h['IDSW']=='True';ax.scatter(f,y,s=85 if sw else 26,c='#c74458' if sw else col,marker='*' if sw else 'o')
   groups=collections.defaultdict(list)
   for h in hh:groups[int(h['track_id'])].append(int(h['original_frame']))
   for tid,ff in groups.items():ax.text(sum(ff)/len(ff),y+.15,f'T{tid}',ha='center',fontsize=10)
  ax.set_yticks([0,1],['V74','V71']);ax.set_xlim(*lim);ax.set_ylim(-.5,1.55);ax.set_title(f'GT{g} native CLEAR matches · star = counted ID switch');ax.set_xlabel('Original video frame');ax.grid(axis='x',alpha=.15)
 fig.suptitle('A recovered observation can expose an identity transition that V71 misses',fontsize=13);fig.savefig(OUT/'native_timelines.png',dpi=160);plt.close(fig)
 gt=np.loadtxt(next(r['GT'] for r in p['inputs'] if r['seed']==SEED and r['sequence']=='MOT17-13-FRCNN'),delimiter=',',ndmin=2)
 pred={a:np.loadtxt(archive('anti_handoff' if a=='V74' else 'V71','MOT17-13-FRCNN'),delimiter=',',ndmin=2) for a in ['V71','V74']};basepath=Path(next(r['GT'] for r in p['inputs'] if r['seed']==SEED and r['sequence']=='MOT17-13-FRCNN')).parents[1]/'img1';fig,axes=plt.subplots(2,3,figsize=(13,9),layout='constrained');image_paths=[]
 panels=[(379,[155,161],(1675,555,1825,790)),(382,[155,161],(1675,555,1825,790)),(389,[155,161],(1675,555,1825,790)),(416,[65,142],(1250,520,1390,725)),(448,[65,142],(585,530,770,750)),(449,[65,142],(550,530,735,750))]
 for ax,(f,gids,crop) in zip(axes.flat,panels):
  im=basepath/f'{f:06d}.jpg';image_paths.append(str(im));ax.imshow(Image.open(im));ax.set_xlim(crop[0],crop[2]);ax.set_ylim(crop[3],crop[1]);ax.set_title(f'Original frame {f}',fontsize=12);ax.set_xticks([]);ax.set_yticks([])
  for gi,color in zip(gids,['#00ecbb','#ffcb54']):
   row=gt[(gt[:,0]==f)&(gt[:,1]==gi)][0];x,y,w,h=row[2:6];ax.add_patch(Rectangle((x,y),w,h,fill=False,lw=2,edgecolor=color));ax.text(x,y-5,f'GT{gi}',color=color,fontsize=10,bbox=dict(facecolor='black',alpha=.65,pad=1))
  local=f-376;hh=[r for r in hits if r['case']=='13_V74' and int(r['frame'])==local and int(r['GT']) in gids]
  for h in hh:
   pr=pred['V74'][(pred['V74'][:,0]==local)&(pred['V74'][:,1]==int(h['track_id']))][0];x,y,w,he=pr[2:6];ax.add_patch(Rectangle((x,y),w,he,fill=False,lw=1.8,ls='--',edgecolor='#ff739b'));ax.text(x,y+he+12,'V74 T'+h['track_id'],color='#ff739b',fontsize=9,bbox=dict(facecolor='black',alpha=.65,pad=1))
 fig.suptitle('Ground truth: green/yellow · V74 output: dashed pink\nTop: overlapping people155/161 · Bottom: previous mixed match and clean65 recovery',fontsize=12);fig.savefig(OUT/'frame_evidence.png',dpi=160);plt.close(fig);c.save(OUT/'image_sources.json',image_paths)
 display=[]
 for r in sel:display.append({k:(r[k] if k=='case' else float(r[k]) if k in ['IDF1','HOTA'] else int(r[k])) for k in ['case','FN','FP','IDSW','Frag','IDF1','HOTA']})
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V75 · V74 seed2 recovery switch audit</title><style>body{margin:0;background:#edf3f5;color:#233c4b;font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95}main{max-width:1180px;margin:auto;background:white;padding:30px}h2{margin-top:36px}.box{padding:20px;background:#e7f3ef;border-left:5px solid #258b80}.warn{background:#fff0dc;border-color:#cb9450}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;text-align:left;border-bottom:1px solid #dae4e9}th{background:#edf2f6}img{width:100%;margin:18px 0}a{color:#087e84}pre{white-space:pre-wrap;background:#f0f5f7;padding:16px}</style><main><p>2026-12-14 · V75 · Frozen V74 seed20261202 causal diagnostics</p><h1>ပိုလာသော ID switch နှစ်ခု ဘယ် recovery ကြောင့်ဖြစ်သလဲ?</h1><div class="box"><b>အကြောင်းရင်းကို ထိန်းချုပ်စမ်းသပ်ပြီး အတည်ပြုထားပါပြီ။</b><p>MOT17-13 မူလ frame379 ရဲ့ T5 tentative confirmation က frame389/GT155 switch ကို ဖြစ်စေသည်။ Frame449 ရဲ့ T95 tentative confirmation က ထို frame/GT65 switch ကို တိုက်ရိုက်ဖြစ်စေသည်။ တစ်ခုချင်းပိတ်ရင် တစ်ခုစီပျောက်ပြီး နှစ်ခုပိတ်ရင် V71 ရဲ့ switch-event set ကို အတိအကျ ပြန်ရသည်။ နှစ်ခုလုံးသည် lost ID အဟောင်းပြန်ယူခြင်းထက် tentative track ကို low-score box ဖြင့် confirm လုပ်ခြင်း ဖြစ်သည်။</p></div>
<h2>၁။ နှိုင်းယှဉ်ခြင်းနှင့် စစ်ဆေးပုံ</h2><p>Epoch4 detections၊OSNet၊V71 association/Kalman/lifecycle၊V74 epoch28 checkpoint နှင့် safe≥0.80/risk≤0.20 thresholds အားလုံး မပြောင်းပါ။ Original V71/V74 replay နှစ်ခုစလုံး sequence တစ်ခုလုံး byte-exact ပြန်တူသည်။ Accepted actions6 ခုလုံးကို တစ်ခုချင်းပိတ်ပြီး full sequence ဆက် run လုပ်သည်။ Action မပိတ်မီ output prefix က V74 နှင့် အတိအကျတူသည်။ Intervention နောက်ပိုင်းတွင် original frozen model ကို automatic ဆက် run သည်။ မူလ frame နံပါတ်ကိုသာ ထို diagnostic အတွက် ပိတ်ထားခြင်းဖြစ်ပြီး GT-based policy အသစ် မတည်ဆောက်ပါ။ GT ကို audit labels/metric/figures အတွက်သာ သုံးသည်။</p><p>V67 scenes ကို မဖတ်၊မသုံးပါ။ New training၊threshold tuning၊checkpoint selection မလုပ်ပါ။ ယခင်သုံးပြီးသော09/13 development windows ပေါ်က post-hoc explanation ဖြစ်သည်။</p>
<h2>၂။ Additional event နှစ်ခု</h2>'''+table(extra,['sequence','original_frame','GT','previous_track','track_id','previous_original_frame','unmatched_gap'])+'''<p>ဇယားထဲက track IDs သည် V74 run တစ်ခုအတွင်းက IDs ဖြစ်သည်။ Recovery ကြောင့် birth အရေအတွက်ပြောင်းလျှင် V71 နှင့် IDs နံပါတ်တူမနေပါ။ Additional switch ကို <b>(scene,frame,GT)</b> ဖြင့် နှိုင်းပြီး raw ID နံပါတ်ကွာတာတစ်ခုတည်းကို error မခေါ်ပါ။ V74 က V71 switch34 ခုလုံးကို ထိန်းထားပြီး အသစ်2 ခုထပ်တိုးသည်။ ပျောက်သွားသော V71 switch မရှိပါ။09 မှာ switch အသစ်မရှိပါ။</p>
<h2>၃။ အကြောင်းရင်း (A): Frame379 → Frame389 / GT155</h2><pre>Original378: tentative T5 မွေးသည်၊history1 ခုသာရှိသည်
Original379: score0.506 low box ကို T5 ဖြင့် confirm လုပ်သည်
             IoU0.892 / cosine0.906
             MLP safe0.886 / risk0.144 → လက်ခံသည်
Original379–381: evaluator က GT155 ကို T5 နှင့် ချိတ်သည်
Original382–383: T5 ကို GT161 နှင့် ချိတ်သည်
Original389: GT155 ပြန် match ရသောအခါ T18 ဖြစ်သည် → IDSW

V71: GT155 ကို379–381တွင် မချိတ်ထားပါ။389တွင် ပထမ match T19
     ဖြစ်သဖြင့် ထိုနေရာ၌ switch မရေတွက်ပါ။</pre><p>ပုံတွင် GT155 နှင့် GT161 က အလွန်ထပ်နေသည်။ Recovery source box နှင့် target box နှစ်ခုလုံးသည် conservative GT-owner test တွင် unique person မသတ်မှတ်နိုင်သော ambiguous boxes ဖြစ်သည်။ ထို့ကြောင့် frame379 မှာ “လူမှားကို clean match လုပ်ခဲ့သည်” ဟု မသက်သေပြပါ။ သို့သော် early ambiguous confirmation က evaluator အတွက် GT155 ရဲ့ ယခင် ID ကို T5 အဖြစ် တည်ဆောက်ပြီး နောက်ပိုင်း new-ID transition ကို ထပ်ပေါ်စေကြောင်း causal test က ပြသည်။ Crop appearance/IoU မြင့်ခြင်းသည် identity သေချာခြင်း မဟုတ်ပါ။</p><p>နောက်ဆက်တွဲ matching trace တွင် frame388 မှ T5→high-box IoU0.173 သာရှိ၍ high gate0.30 ကို မဖြတ်ပါ။ အဲဒီ high box ဖြင့် T18 အသစ်မွေးပြီး frame389 တွင် confirm လုပ်သွားသည်။ ထိုအချိန် T5 ၏ IoU0.151 လည်း gate မဖြတ်ပါ။ ထို့ကြောင့် early confirmation → ambiguous continuation → old-track gate rejection → new-track confirmation ဆိုသော chain ဖြစ်သည်။</p><p>Frame379 တစ်ခုတည်းပိတ်လျှင် IDSW36→35၊FN1716→1718၊Frag72→71 ဖြစ်သည်။ Extra event389/GT155 အတိအကျ ပျောက်သည်။</p>
<h2>၄။ အကြောင်းရင်း (B): Frame449 / GT65</h2><pre>Original416: evaluator ၏ နောက်ဆုံး GT65 match သည် T14 ဖြစ်ခဲ့သည်
             ထို T14 ၏ history အများစုသည် GT142 ဖြစ်သည်
Original448: GT65 ၏ clean high-score box ဖြင့် tentative T95 မွေးသည်
Original449: GT65 low-score box ကို T95 ဖြင့် confirm လုပ်သည်
             IoU0.312 / cosine0.847 / detector score0.557
             MLP safe0.881 / risk0.173 → လက်ခံသည်
Evaluator: GT65 ၏ နောက်ဆုံး native ID T14 → T95 ဖြစ်၍ IDSW

V71:449မှာ output မရှိသဖြင့် ထိုနေရာတွင် IDSW မရေတွက်ပါ။
    နောက်ပိုင်း453/457တွင် V71/V74 နှစ်ခုစလုံး၌ switch များရှိသည်။</pre><p><b>ဒီ recovery ရဲ့ source နှင့် target က GT65 တူညီသော clean same-person pair ဖြစ်သည်။</b> ထို့ကြောင့် ဤနေရာတွင် person A မှ person B သို့ တိုက်ရိုက်မှားချိတ်သည်ဟု မဆိုရပါ။ Native metric က 32 unmatched frames မတိုင်ခင်က mixed-history ID နှင့် နှိုင်းပြီး ID ပြောင်းသည်ဟု ရေတွက်သည်။ မှန်သော observation တစ်ခုကို ထပ်မြင်နိုင်ခြင်းကြောင့် IDSW counter တိုးနိုင်သော အခြေအနေဖြစ်သည်။ Original low-score confirmation က policy scope အပြင်ဘက်ဖြစ်၍ V74 က ထပ်ခွင့်ပြုခဲ့ခြင်း ဖြစ်သည်။</p><p>Frame449 ရဲ့ old native ID T14 သည် retained confirmed pool ထဲတွင် ရှိသော်လည်း GT65 box နှင့် predicted IoU0.000 ဖြစ်၍ original recovery gate ကို မဖြတ်ပါ။ T14 ကို မဖြစ်မနေ ပြန်ချိတ်ခြင်းသည် လူမှန် ID ထိန်းခြင်းဟု ယူဆမရပါ—၎င်း၏ history က GT142 နှင့် ရောနေပြီးဖြစ်သည်။</p><p>Frame449 ကို ပိတ်လျှင် IDSW36→35၊FN1716→1717၊Frag72→71 ဖြစ်သည်။ Extra event449/GT65 အတိအကျ ပျောက်သည်။</p><img src="native_timelines.png" alt="Native matched identity timelines"><img src="frame_evidence.png" alt="Actual frames showing overlapping people and identity recovery">
<h2>၅။ Controlled ablations — scene13 တစ်ခုတည်း</h2>'''+table(display,['case','FN','FP','IDSW','Frag','IDF1','HOTA'])+'''<img src="causal_comparison.png" alt="Causal switch ablations"><div class="box warn"><p>Frame379+449 နှစ်ခုကို ပိတ်ထားသော diagnostic က FN1731→1719၊IDSW34→34၊Frag70→70 ဖြစ်သော်လည်း FP418→423 ဖြစ်နေသည်။ ထို့ကြောင့် full-quality solution မဟုတ်ပါ။ အမှားကို သိပြီးမှ frame နံပါတ်ရွေးပိတ်ထားသဖြင့် deployable model result သို့မဟုတ် independent improvement ဟု မတင်ပြရပါ။ V74 model ၏ original result ကို အစားမထိုးပါ။</p></div>
<h2>၆။ Accepted recovery6 ခုလုံး၏ causal effect</h2><p>အောက်က Δ သည် <b>ထို recovery ကို ပိတ်ထားခြင်း − မူလ V74</b> ဖြစ်သည်။ ΔFN positive ဆိုလျှင် ပိတ်လိုက်လို့ miss ပိုများသွားသည်။ ΔIDSW negative ဆိုလျှင် ပိတ်လိုက်လို့ switches လျော့သွားသည်။</p>'''+table(causal,['sequence','recovery_original_frame','source_kind','safe_score','risk_score','FN_delta_skipping_vs_V74','FP_delta_skipping_vs_V74','IDSW_delta_skipping_vs_V74','Frag_delta_skipping_vs_V74','extra_switches_removed'])+'''<p>Frame559 recovery ကို ပိတ်လျှင် FN12 ခုတိုးသော်လည်း IDSW မပြောင်းပါ—ဤ trajectory တွင် benefit ရှိသော action ဖြစ်သည်။ Frame692 recovery ကို ပိတ်လျှင် FP4 ခုလျော့ပြီး FN/IDSW မပြောင်းပါ။ Frame550 နှင့် scene09/frame487 ကို ပိတ်သောအခါ အဓိက native metrics မပြောင်းပါ။ ဒါတွေသည် error analysis ဖြစ်ပြီး အဲဒီ frame များဖြင့် threshold ပြန်မရွေးပါ။</p>
<h2>၇။ Model အတွက် ဘာသိလာသလဲ?</h2><ul><li>လက်ရှိ recovery6 ခုလုံးသည် tentative confirmation ဖြစ်နေသည်။ Lost ID အဟောင်းကို တကယ်ပြန်ရစေသည့် learned re-linking အောင်မြင်မှုဟု မဆိုနိုင်သေးပါ။</li><li>Single-observation tentative source နှင့် overlap ဖြစ်သော crop ကို safe confidence မြင့်ပေးနိုင်သည်။ လက်ရှိ score သည် calibrated safety probability မဟုတ်ပါ။</li><li>Same-person pair classification မှန်ခြင်းနှင့် native ID continuity ကောင်းခြင်း မတူပါ။ ယခင် corrupted/native ID history၊crowd overlap၊နောက်ဆက်တွဲ lifespan ကိုပါ audit ရန် လိုသည်။</li><li>ပိုပြီး train လုပ်ရုံဖြင့် ဖြေရှင်းနိုင်ကြောင်း သက်သေမရှိပါ။ Training scenes ထဲမှ overlapping-person tentative continuations နှင့် prior-ID-conflict examples ကို ထပ်စုရန် ဤ audit က အကြောင်းရင်းပေးသည်။ ဒီ09/13/V67 frame များကို training/tuning data အဖြစ် မသုံးရပါ။</li></ul>
<h2>၈။ Professor ကို ပြောနိုင်သည့် အနှစ်ချုပ်</h2><div class="box"><p>“V74 မှာ ပိုလာတဲ့ switch နှစ်ခုကို recovery တစ်ခုချင်းဖယ်ပြီး full sequence ပြန်စမ်းခဲ့ပါတယ်။ နှစ်ခုလုံးက tentative track ကို low-score box နဲ့ confirm လုပ်တဲ့အဆင့်က ဖြစ်ပါတယ်။ တစ်ခုက overlap ဖြစ်နေတဲ့ လူနှစ်ယောက်ရဲ့ early confirmation နောက်မှ ID ကွဲတာဖြစ်ပြီး၊နောက်တစ်ခုက same-person match မှန်ပေမယ့် evaluator ရဲ့ ယခင် mixed ID နဲ့ ကွာလို့ switch ရေတွက်တာဖြစ်ပါတယ်။ ဒါကြောင့် same-person matching မှန်ခြင်းနဲ့ ID continuity ကို သီးခြားအကဲဖြတ်ဖို့လိုကြောင်း သိရပါတယ်။ Model ပြန်မရွေးထားသလို V67 ကိုလည်း မသုံးထားပါဘူး။”</p></div>
<h2>၉။ Reproducible artifacts</h2><ul>'''+''.join(f'<li><a href="{file}">{label}</a></li>' for file,label in [('summary.json','Full audit summary'),('additional_switches.csv','Two additional native events'),('recovery_attribution.csv','All six leave-one-out causal effects'),('metrics.csv','Full-sequence intervention metrics'),('switch_events.csv','All native switch histories'),('actions.json','Action scores, features and source histories'),('stage_detail.json','Detailed normal-stage candidate/gate traces'),('state_detail.json','Relevant track history and Kalman states'),('replay_checks.json','Exact replay and prefix controls'),('evaluation_checks.json','Original native metric parity'),('plan.json','Post-hoc diagnostic plan'),('../../safe_recovery_enrichment_v74/results/report_my.html','Unchanged original V74 report')])+'''</ul></main></html>''';(OUT/'report_my.html').write_text(h)
 print(json.dumps(dict(extra=extra,causal=causal),indent=2));print('REPORT COMPLETE',flush=True)
if __name__=='__main__':main()

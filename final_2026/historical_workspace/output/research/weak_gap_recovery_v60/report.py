from pathlib import Path
import csv,json,statistics,os,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v60')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ARMS=['control','raw_gap1','safe_gap1','safe_continuation'];NAMES=['Epoch4 control','Raw gap1','Safe gap1','Safe continuation'];METRICS=['IDF1','HOTA','FP','FN','IDSW','Frag'];COLORS=['#29475d','#c68f60','#219c8c','#8773b5'];SEEDS=[20261201,20261202,20261203]
def read(p):
 with p.open(newline='') as h:return list(csv.DictReader(h))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 allrows=read(OUT/'tracking/validation_development_half/metrics.csv');rows=[r for r in allrows if r['sequence']=='COMBINED_SEQ'];means=[];tests={};audit=json.loads((OUT/'audit_summary.json').read_text());events=json.loads((OUT/'weak_audits.json').read_text())
 for a in ARMS:
  rr=[r for r in rows if r['variant'].startswith(a+'_s')];assert len(rr)==3;means.append(dict(arm=a,**{m:statistics.mean(float(r[m]) for r in rr) for m in METRICS}))
 for a in ARMS[1:]:
  per={}
  for seed in SEEDS:
   b=next(r for r in rows if r['variant']==f'control_s{seed}');r=next(r for r in rows if r['variant']==f'{a}_s{seed}');delta={m:float(r[m])-float(b[m]) for m in METRICS};per[str(seed)]=dict(delta=delta,FN_not_worse=delta['FN']<=0,IDSW_not_worse=delta['IDSW']<=0,IDF1_not_worse=delta['IDF1']>=-1e-9,HOTA_not_worse=delta['HOTA']>=-1e-9)
  meanFN=next(r['FN'] for r in means if r['arm']==a);baseFN=means[0]['FN'];core=meanFN<baseFN and all(r['FN_not_worse'] and r['IDSW_not_worse'] for r in per.values());full=core and all(r['IDF1_not_worse'] and r['HOTA_not_worse'] for r in per.values());seqstable=True
  for seed in SEEDS:
   for scene in ['MOT17-09-FRCNN','MOT17-13-FRCNN']:
    r=next(x for x in allrows if x['variant']==f'{a}_s{seed}' and x['sequence']==scene);b=next(x for x in allrows if x['variant']==f'control_s{seed}' and x['sequence']==scene);seqstable &= int(r['IDSW'])<=int(b['IDSW'])
  tests[a]=dict(per_seed=per,core_FN_IDSW_goal_pass=bool(core),full_quality_constraint_pass=bool(full),per_sequence_IDSW_not_increased=bool(seqstable),mean_FN_change=meanFN-baseFN,weak_candidates=sum(1 for r in events if r['variant'].startswith(a+'_s')),weak_assigned=sum(r['assigned'] for r in events if r['variant'].startswith(a+'_s')))
 eligible=[r for r in means[1:] if tests[r['arm']]['full_quality_constraint_pass']];selected=min(eligible,key=lambda r:(r['FN'],-r['HOTA'],-r['IDF1'],r['FP'],0 if r['arm'].startswith('safe') else 1))['arm'] if eligible else None
 summary=dict(means=means,tests=tests,selected_variant=selected,independent_confirmation=False,no_training=True,all_weights_fixed=True,scope='PreviouslyinspectedMOT09/13development636frames,all3seeds;noGTindecisions',audit=audit)
 save(OUT/'summary.json',summary)
 with (OUT/'seed_means.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
 fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
 for ax,m in zip(axes.flat,METRICS):
  vv=[r[m] for r in means];ax.bar(range(4),vv,color=COLORS);ax.set_xticks(range(4),['E4 control','Raw gap1','Safe gap1','Safe chain'],fontsize=9);ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vv)*1.18);ax.spines[['top','right']].set_visible(False)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.3f}' if m in ['IDF1','HOTA'] else f'{v:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V60 · Epoch4 + 0.08–0.10 short-gap recovery\nThree-seed means · Same fixed weights · Reused development, 636 frames',fontsize=14);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
 table='<table><tr><th>Method</th>'+''.join(f'<th>{m}</th>' for m in METRICS)+'</tr>'
 for name,r in zip(NAMES,means):table+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in METRICS)+'</tr>'
 table+='</table>';criteria='<table><tr><th>Method</th><th>FN↓ / IDSW not worse, each seed</th><th>Also IDF1/HOTA not worse, each seed</th><th>Each scene IDSW stable</th><th>Weak assignments, all seeds</th></tr>'
 for a,name in zip(ARMS[1:],NAMES[1:]):
  t=tests[a];criteria+=f'<tr><td>{name}</td><td>{t["core_FN_IDSW_goal_pass"]}</td><td>{t["full_quality_constraint_pass"]}</td><td>{t["per_sequence_IDSW_not_increased"]}</td><td>{t["weak_assigned"]}</td></tr>'
 criteria+='</table>'
 verdict=f'သတ်မှတ်ထားသော per-seed FN/IDSW/IDF1/HOTA စည်းကမ်းကို ပြည့်မီသော variant: {selected}။ Development candidate သာဖြစ်ပြီး independent confirmation မဟုတ်ပါ။' if selected else 'ဒီစမ်းသပ်မှုတွင် FN လျော့ပြီး seed အားလုံး၏ IDSW မတိုးစေရန် ရည်မှန်းချက် မပြည့်မီပါ။ Raw recovery သည် mean FN 2.667 သာ လျော့ပြီး seed တစ်ခု၏ IDSW 1 တိုးသည်။ Safe variants သည် IDSW မတိုးပေမယ့် FN မလျော့ဘဲ FP တိုးသည်။ Epoch 4 control ကို လောလောဆယ် ဆက်ထားပါ။'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V60 — Low-score short-gap recovery</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#243d4b;margin:0}main{max-width:1120px;margin:auto;padding:32px;background:white}h2{margin-top:35px}.box{padding:20px;background:#e8f4f0;border-left:5px solid #178e87}.warn{background:#fff4e5;border-color:#c89550}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d9e4e9;text-align:left}th{background:#eef4f7}img{width:100%}pre{padding:18px;background:#f2f6f8;line-height:1.8;overflow:auto}a{color:#087d83}</style><main><p>2026-12-12 · V60 · Fixed epoch4 + weak-box recovery</p><h1>FN ကို လျှော့ပြီး ID switches မတိုးအောင် လုပ်နိုင်သလား?</h1><div class="box"><b>စမ်းသပ်ပြီးပါပြီ။</b><p>'''+verdict+'''</p></div><h2>၁။ ရလဒ်</h2><div class="scroll">'''+table+'''</div><img src="comparison.png" alt="Four recovery variants, six tracking metrics"><p>Seed သုံးခု၏ ပျမ်းမျှ ဖြစ်သည်။ Count ဒဿမများသည် seed ပျမ်းမျှကြောင့် ဖြစ်သည်။ FN သည် person-frame count ဖြစ်ပြီး unique လူအရေအတွက် မဟုတ်ပါ။ IDF1/HOTA မြင့်လေကောင်း၊ counts နည်းလေကောင်းသည်။</p><h2>၂။ User goal ကို ပြည့်မီသလား?</h2><div class="scroll">'''+criteria+'''</div>
<p>Core goal သည် mean FN လျော့ပြီး seed တစ်ခုစီတွင် FN / IDSW မတိုးခြင်း ဖြစ်သည်။ ပိုပြည့်စုံသော acceptance rule တွင် seed တစ်ခုစီ၏ IDF1 / HOTA မကျခြင်းကိုပါ ထည့်ထားသည်။ Per-scene IDSW ကိုလည်း သီးခြားပြထားသည်။ စည်းကမ်းများကို metrics မကြည့်မီ သတ်မှတ်ထားပြီး၊ မပြည့်မီလျှင် margins / thresholds ကို ထပ်ရွှေ့ထားခြင်း မရှိပါ။</p>
<h2>၃။ ပြောင်းထားသောအပိုင်း</h2><pre>Fixed epoch4 YOLO → NMS floor0.08
  ├─ score ≥0.10: original stages / features unchanged
  └─ 0.08≤score&lt;0.10: additional weak candidates only
                ↓ after all normal associations
   Unmatched confirmed track, exactly one missed frame
                ↓ IoU ≥0.5 + frozen V31 score
       Raw OR safe ambiguity rules → weak recovery

No weak births / tentative confirmations / gallery updates
Original high/low/recovery(K4)/confirmation/birth rules retained</pre>
<p>Gap 1 ဆိုသည်မှာ ဥပမာ frame 10 တွင် နောက်ဆုံးမြင်ပြီး frame 11 ကို လွတ်ကာ frame 12 တွင် ပြန်ချိတ်ခြင်းဖြစ်သည်။ Raw arm တွင် frozen V31 learned reward positive ဖြစ်ပြီး original IoU gate ဖြတ်နိုင်မှ Hungarian assignment လုပ်သည်။ Safe arm တွင် EMA cosine ≥0.8၊ last-high cosine ≥0.8 နှင့် row / column reward margin နှစ်ခုလုံး ≥0.2 ကို ထပ်လိုသည်။ No-match score ကို reward ထဲ ထည့်တွက်ထားသည်။ Margins သည် probability မဟုတ်ပါ။</p>
<p>Row margin သည် ဒီ track အတွက် အခြား weak box များနှင့် no-match ကို ကျော်နိုင်မှု ဖြစ်သည်။ Column margin သည် ဒီ weak box အတွက် အခြား competing tracks နှင့် no-match ကို ကျော်နိုင်မှု ဖြစ်သည်။ ဒီ competitors သည် additional weak stage အတွင်း candidates များသာ ဖြစ်ပြီး scene ရှိ လူအားလုံး မဟုတ်ပါ။ ထို့ကြောင့် local margin သည် identity proof မဟုတ်ပါ။</p>
<h2>၄။ Safe continuation ကို ဘာကြောင့် ခွဲစမ်းသလဲ?</h2><p>Gap 1 သာခွင့်ပြုလျှင် weak box ဖြင့် ပြန်ချိတ်ပြီး နောက် frame မှာ weak box ပဲဆက်ထွက်ပါက gap 0 ဖြစ်သွား၍ ပြန်ပယ်ခံနိုင်သည်။ Safe continuation arm သည် <b>အရင် weak recovery လက်ခံပြီးသား track</b> အတွက်သာ gap 0 weak continuation ကို ခွင့်ပြုသည်။ တူညီသော safety checks ကို frame တိုင်း ပြန်စစ်ပြီး normal match ရလျှင် continuation privilege ကို ဖယ်သည်။ မူလ active track အားလုံးကို weak boxes ချိတ်ခွင့် ပေးခြင်း မဟုတ်ပါ။</p><p>ဒီ variant ကို toy/code mechanism အပေါ်မူတည်၍ <b>tracking metrics မတွက်မီ</b> amendment အဖြစ် ထည့်ထားသည်။ Extraction floor၊ weights နှင့် cache data မပြောင်းပါ။ မူလ plan နှင့် amendment ကို သိမ်းထားသည်။</p>
<h2>၅။ GT audit — inference ပြီးမှ စစ်ထားခြင်း</h2><pre>'''+html.escape(json.dumps(audit['accepted_labels'],indent=2))+'''</pre><p>အထက်က accepted weak edges ကို recent source history နှင့် gallery GT owner တူညီမှ locally-same / locally-wrong ဟု ခွဲသည်။ မသေချာသော source / crop ကို unknown အဖြစ်ထားသည်။ ဒါသည် conservative GT-IoU operational label ဖြစ်ပြီး global original track ID ကို အပြည့်သက်သေပြခြင်း မဟုတ်ပါ။ Repeated seeds နှင့် person-frames ပါဝင်၍ unique လူအရေအတွက် မဟုတ်ပါ။</p>
<p>Accepted frame ကို native evaluator ဖြင့် သီးခြားစစ်ရာတွင် raw matches 15 ခုမှ TP 3 ခု၊ FP 11 ခု၊ ignore preprocessing ဖြင့် ဖယ်ထားသော output 1 ခု ဖြစ်သည်။ Safe arm တစ်ခုစီ၏ accepted matches 3 ခုလုံးသည် evaluated FP ဖြစ်သည်။ ဒီကိန်းများသည် seeds သုံးခု၏ စုစုပေါင်းဖြစ်ပြီး independent လူအရေအတွက် မဟုတ်ပါ။ TP box ဖြစ်ခြင်းတစ်ခုတည်းဖြင့် ID အဟောင်းမှန်ကြောင်း မဆိုလိုပါ။</p><pre>'''+html.escape(json.dumps(audit.get('accepted_frame_output_status',{}),indent=2))+'''</pre>
<p>Baseline က လွတ်ထားသော person-frame ထဲတွင် clean GT-owned weak box ရှိမှုကို <a href="weak_support.csv">weak support audit</a> တွင် ပြထားသည်။ ထို count သည် FN အားလုံးကို ပြန်ရနိုင်မည့် အရေအတွက် သို့မဟုတ် causally guaranteed improvement မဟုတ်ပါ။ Accepted weak edges အရေအတွက်နှင့် total FN change သည်လည်း မတူနိုင်ပါ—update တစ်ခုက နောက် frames ၏ prediction / matching ကိုပါ ပြောင်းနိုင်သည်။</p>
<h2>၆။ Fair comparison စစ်ဆေးမှု</h2><p>မူလ ≥0.10 detections အားလုံးကို .08 NMS ဖြင့် ပြန်တွက်ရာတွင် frame တိုင်း archived E4 နှင့် numeric exact တူကြောင်း စစ်ထားသည်။ Strong descriptors ကို row-aligned အတိအကျပြန်သုံးပြီး weak crop descriptors ကို အသစ်ထုတ်သည်။ Off mode သည် augmented detections ပါသော်လည်း original tracker နှင့် archived E4 output တို့ကို seed / scene ခြောက်ခုလုံး full-frame exact ပြန်ထုတ်နိုင်သည်။</p><p>Unit tests 9 ခုတွင် weak birth / tentative confirmation မဖြစ်ခြင်း၊ exact-gap scope၊ row / column ambiguity rejection၊ gallery မပြောင်းခြင်းနှင့် safe continuation rules တို့ကို စစ်ထားသည်။ YOLO / OSNet / V31 weights မပြောင်းပါ။ GT သည် evaluation နှင့် post-hoc diagnostic labels အတွက်သာ ဖြစ်သည်။</p>
<div class="box warn"><b>ကန့်သတ်ချက်</b><p>မြင်ပြီးသား MOT17-09/13 development windows 636 frames သာ ဖြစ်သည်။ Independent confirmation မရှိသေးပါ။ Weak score feature 0.08–0.10 သည် မူလ V31 training floor အောက်သို့ ဝင်လာသော input shift ဖြစ်သည်။ Motion၊ appearance နှင့် margin စည်းကမ်းများက နေရာ / ပုံစံကို စစ်ပေးသော်လည်း မှန်သောလူကို အမြဲရွေးပေးမည်ဟု အာမမခံပါ။</p></div>
<h2>၇။ Evidence</h2><ul><li><a href="summary.json">Full results / per-seed constraint checks</a> · <a href="seed_means.csv">Seed means</a> · <a href="tracking/validation_development_half/combined_metrics.csv">Raw combined metrics</a></li><li><a href="tracking/validation_development_half/metrics.csv">Per-scene metrics</a> · <a href="replay_checks.json">Full baseline parity</a> · <a href="weak_audits.json">GT-free candidate decisions</a></li><li><a href="audit_summary.json">GT diagnostic summary</a> · <a href="weak_support.csv">Available clean weak support</a>'''
 if (OUT/'accepted_weak_labels.csv').exists():h+=' · <a href="accepted_weak_labels.csv">Accepted-edge GT labels</a>'
 h+='</li><li><a href="plan.json">Locked amended plan</a> · <a href="plan_initial_gap1.json">Original plan</a> · <a href="pre_metric_amendment.json">Pre-metric continuation amendment</a></li></ul></main></html>';(OUT/'report_my.html').write_text(h);print(json.dumps(dict(means=means,tests=tests,selected_variant=selected),indent=2));print('REPORT COMPLETE')
if __name__=='__main__':main()

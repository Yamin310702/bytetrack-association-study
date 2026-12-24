"""Summarize completed, locked experiments without training or selecting models."""
from pathlib import Path
import csv, json, statistics, html, os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v56')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
ARMS=['original','thin_fusion','restored_fusion','bounded_residual']
LABELS=['Own V31','Thin fusion','Restored fusion','Bounded residual']
METRICS=['IDF1','HOTA','FP','FN','IDSW','Frag']
COLORS=['#253f5b','#cc6575','#15988c','#9273b7']
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
means=[]; checks={}; raw={}
for scope in ['validation_development_half','observed_transfer']:
    rows=read(OUT/'tracking'/scope/'combined_metrics.csv');raw[scope]=rows
    for arm in ARMS:
        rr=[r for r in rows if r['variant'].startswith(arm+'_s')]
        assert len(rr)==3
        means.append(dict(scope=scope,arm=arm,seeds=3,**{m:statistics.mean(float(r[m]) for r in rr) for m in METRICS}))
    checks[scope]={}
    for seed in [20261201,20261202,20261203]:
        by={a:next(r for r in rows if r['variant']==f'{a}_s{seed}') for a in ARMS}
        better={m:(float(by['restored_fusion'][m])>float(by['thin_fusion'][m]) if m in ['IDF1','HOTA'] else float(by['restored_fusion'][m])<float(by['thin_fusion'][m])) for m in METRICS}
        assert all(better.values())
        checks[scope][str(seed)]=dict(restored_better_than_thin_all_six_metrics=better,
            residual_minus_original={m:float(by['bounded_residual'][m])-float(by['original'][m]) for m in METRICS})
write(OUT/'seed_means.csv',means)
save(OUT/'comparison_checks.json',checks)
def row(scope,arm):return next(r for r in means if r['scope']==scope and r['arm']==arm)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'#f7fafc','axes.facecolor':'#f7fafc'})
for scope,title in [('validation_development_half','MOT17 reused development windows · 636 frames'),('observed_transfer','DanceTrack already-observed diagnostic · 3,108 frames')]:
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,m in zip(axes.flat,METRICS):
        vv=[row(scope,a)[m] for a in ARMS]
        ax.bar(range(4),vv,color=COLORS,width=.65)
        ax.set_xticks(range(4),['V31','Thin','Restored','Residual'],fontsize=10)
        ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'))
        ax.set_ylim(0,max(vv)*1.19)
        for x,y in enumerate(vv):ax.text(x,y+max(vv)*.025,f'{y:.2f}' if m in ['IDF1','HOTA'] else f'{y:,.1f}',ha='center',fontsize=10)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle(title+'\nMean over three seeds; no independent confirmation',fontsize=16)
    fig.savefig(OUT/f'{scope}.png',dpi=160);plt.close(fig)

def table(scope):
    s='<div class="scroll"><table><tr><th>Model</th>'+''.join(f'<th>{m} {"↑" if m in ["IDF1","HOTA"] else "↓"}</th>' for m in METRICS)+'</tr>'
    for a,l in zip(ARMS,LABELS):
        r=row(scope,a);s+=f'<tr><td>{l}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in METRICS)+'</tr>'
    return s+'</table></div><p class="small">Seed တစ်ခုစီတွင် sequence-combined evaluator ရလဒ်ကို အရင်တွက်ပြီးမှ seed သုံးခု၏ ပျမ်းမျှယူထားသည်။ Frame chunk IDF1/HOTA ကို ပျမ်းမျှယူထားခြင်း မဟုတ်ပါ။ Count ဒဿမများသည် seed ပျမ်းမျှ ဖြစ်သည်။</p>'
ledger=read(OUT/'research_ledger.csv')
translations=[
('Official ByteTrack ပြန်စမ်းခြင်း','တူညီသော detection များဖြင့် reference ရလဒ်ကို ပြန်ထုတ်နိုင်ခဲ့သည်။ Low-score second matching သည် FN ကို ကူညီသော်လည်း FP တိုးနိုင်သည်။'),
('ကိုယ်ပိုင် အဓိက modules','Kalman filter၊ Hungarian၊ two-stage association နှင့် lifecycle ကို ကိုယ်တိုင်ရေးပြီး စစ်ဆေးထားသည်။ Numerical correctness သည် လူ ID အမြဲမှန်ကြောင်း အာမမခံပါ။'),
('Low threshold / adaptive floor','Threshold နိမ့်လျှင် box ပိုရနိုင်သော်လည်း false box ပါလာနိုင်သည်။ Dataset တိုင်းအတွက် အကောင်းဆုံး threshold တစ်ခုတည်း မတွေ့ပါ။'),
('Distance gate / Kalman R','Mahalanobis သည် ခန့်မှန်းနေရာ၏ မသေချာမှုကို ထည့်တွက်သည်။ ထိုနေရာရှိလူက ID အဟောင်းလားဆိုတာ မဆုံးဖြတ်နိုင်ပါ။ Score-scaled R တွင် metric trade-off ရှိသည်။'),
('Gap recovery / birth','ပြန်ချိတ်ခွင့် ပိုပေးလျှင် FN လျော့နိုင်သော်လည်း မှားချိတ်မှု၊ duplicate နှင့် fragmentation တိုးနိုင်သည်။'),
('Appearance + EMA','လူ၏ပုံပန်းသွင်ပြင်က နေရာတစ်ခုတည်းထက် ခွဲခြားရာတွင် ကူညီသည်။ မှားသောလူ၏ feature ကို EMA ထဲထည့်မိလျှင် နောက်ပိုင်းလည်း မှားနိုင်သည်။'),
('GRU / motion correction','နေရာပိုမှန်လာခြင်းနှင့် လူ ID ပိုမှန်လာခြင်းသည် မတူပါ။ စမ်းသပ်ထားသော motion correction များတွင် identity အကျိုး တသမတ်တည်း မရှိပါ။'),
('Shared YOLO + motion training','Backpropagation ဖြင့် လေ့ကျင့်မှု လုပ်ထားပြီးဖြစ်သည်။ နောက်ဆုံး association နှိုင်းယှဉ်မှုများတွင် detector checkpoint ကို တူညီစွာ ထိန်းထားသည်။'),
('V29 → V31 neural ranker','Training context တိုးချဲ့ထားသော ကိုယ်ပိုင် MLP ဖြစ်သည်။ V31 ကို ဆက်သုံးခြင်းသည် neural model မတည်ဆောက်သေးခြင်း မဟုတ်ပါ။'),
('Recovery gap sweep','Gap 0 / 1 / 4 / 8 တွင် FN၊ IDSW၊ Frag တို့ အလဲအလှယ်ရှိသည်။ Metric အားလုံးအတွက် gap တစ်ခုတည်းက အကောင်းဆုံး မဟုတ်ပါ။'),
('GT gate audit','သတ်မှတ်ထားသော missing-gap subset အတွင်း correct candidate ကို gate က ပယ်နိုင်ကြောင်း တွေ့ခဲ့သည်။ FN အားလုံး၏ ဘယ်ရာခိုင်နှုန်းကို ပြင်နိုင်မည်ဟု မဆိုလိုပါ။'),
('Candidate gate ချဲ့ခြင်း','Candidate ပိုရသော်လည်း ပြိုင်ဘက် မှားသော box များလည်း တိုးသည်။ Frozen scorer အတွက် candidate distribution ပြောင်းသွားသည်။'),
('V49 adaptive fusion','Architecture အသစ်နှင့် training data / label rule ကို တစ်ပြိုင်တည်း ပြောင်းထားသောကြောင့် အရင် failure ကို architecture တစ်ခုတည်းကြောင့်ဟု မကောက်နိုင်ပါ။'),
('V50 hard replay','အားနည်းသော fusion မှ hard examples 124 ခု ထည့်ခြင်းသည် မူလ V31 ၏ ခက်ခဲသော context များကို ပြန်မပြည့်စုံစေပါ။'),
('IDSW mechanism audit','ရှင်းလင်းစွာ စစ်နိုင်သောအမှုအချို့တွင် motion / appearance score အားကွာခြားမှု ရှိသည်။ စစ်ထားသော အမှုနည်းနည်းဖြင့် error အားလုံးကို ရှင်းမပြနိုင်ပါ။'),
('Calibration','Scalar အနည်းငယ်ကိုလည်း gradient ဖြင့် train လုပ်နိုင်သည်။ IDSW / FP လျော့သော်လည်း FN တိုးနိုင်ပြီး static CE က whole-video tracking ကို အပြည့်မကိုယ်စားပြုပါ။'),
('Joint fusion training','Head အားလုံး train လုပ်ပြီး gradient နှင့် weight update ကို စစ်ထားသည်။ Parameters ပိုများခြင်းက ပိုကောင်းကြောင်း မသက်သေပြနိုင်ပါ။'),
('Retention-aware selection','ပိုကျယ်သော development selection တွင် မူလ trained checkpoint ကိုပဲ ပြန်ရွေးခဲ့သည်။ Constraint ကြောင့် model အသစ် တိုးတက်လာခြင်း မရှိပါ။'),
('V55 DanceTrack transfer','အဲဒီအချိန်က မသုံးဖူးသော sequences တွင် fusion / calibration က V31 ကို မကျော်နိုင်ခဲ့ပါ။ ယခု မြင်ပြီးသားဖြစ်၍ ထပ်စမ်းခြင်းကို independent test ဟု မခေါ်ပါ။')]
history=''
for i,(r,(name,explain)) in enumerate(zip(ledger,translations),1):
    history+=f'<tr><td>{i}</td><td><b>{name}</b><br><span class="small">{html.escape(r["protocol"])}</span></td><td>{explain}<br><a href="../{html.escape(r["source"],quote=True)}">မူရင်း evidence</a></td></tr>'
budget=[]
for arm in ARMS[1:]:
    for seed in [20261201,20261202,20261203]:
        r=json.loads((OUT/'models'/arm/f's{seed}'/'summary.json').read_text())
        assert r['updates']==4320 and r['epochs']==30 and all(v>0 for v in r['gradient_max'].values())
        budget.append(dict(arm=arm,seed=seed,parameters=r['trainable_parameters'],selected_epoch=r['best_epoch'],updates=r['updates'],changed=r['selected_weights_changed']))
write(OUT/'training_verification.csv',budget)
save(OUT/'solution_decision.json',dict(primary_finding='Restoring the full data pipeline improved the same fusion architecture against thin-data control on all six metrics in every seed on both observed scopes.',recommended_current_reference='Own trained V31 neural association model; not an off-the-shelf non-neural fallback.',new_fusion_status='Strong data-repair evidence, but not a consistent replacement for V31.',bounded_residual_status='Not promoted: tiny mixed MOT changes and lower DanceTrack IDF1/HOTA in all three seeds.',independent_confirmation=False,causal_limit='Data intervention includes context/state coverage and label-policy differences; counts alone are not isolated causal factors.',future_target='Mine verified V31 failure contexts on training sequences; preserve difficult/no-match coverage and label audit; select with closed-loop development tracking, then lock a genuinely unseen labeled evaluation.'))
report='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Tracking research — complete analysis and solution</title>
<style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;background:#edf2f5;color:#203447;line-height:1.95;margin:0}main{max-width:1120px;margin:auto;padding:36px 28px;background:#fff}h1,h2,h3{line-height:1.6}h1{font-size:29px}h2{margin-top:42px;border-bottom:2px solid #dce8ec;padding-bottom:10px}p{margin:14px 0}.tag{color:#137f76;font-weight:bold}.callout{background:#eaf5f1;border-left:5px solid #15988c;padding:18px 23px;border-radius:8px}.warning{background:#fff3e4;border-color:#d69b45}.small{font-size:13px;color:#586c79}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px}td,th{border-bottom:1px solid #dce5e9;padding:11px;text-align:left;vertical-align:top}th{background:#eef4f7;white-space:nowrap}img{width:100%;height:auto}a{color:#087e83}code,pre{font-family:Menlo,monospace;font-size:13px}pre{overflow:auto;background:#f1f5f8;padding:18px;line-height:1.8}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:15px}.card{border:1px solid #dce5e9;border-radius:10px;padding:16px}@media print{body{background:white}main{padding:0}h2{break-after:avoid}img{break-inside:avoid}.scroll{overflow:visible}}</style><main>
<span class="tag">2026-12-12 · V56 · Completed experiment analysis</span>
<h1>သုတေသနအားလုံးကို ပြန်သုံးသပ်ခြင်းနှင့် လက်ရှိ အခိုင်မာဆုံး ဖြေရှင်းလမ်း</h1>
<div class="callout"><b>အဓိကအဖြေ — Model ကို ပိုကြီးအောင်လုပ်ခြင်းထက် training data pipeline ကို အရင်ပြင်ရန် အထောက်အထား ပိုခိုင်မာပါသည်။</b><p>Data ပြန်ဖြည့်ထားသော Fusion သည် data နည်းသော Fusion ထက် MOT နှင့် DanceTrack နှစ်ခုလုံး၏ seed သုံးခုစလုံးတွင် IDF1၊ HOTA၊ FP၊ FN၊ IDSW၊ Frag ခြောက်မျိုးလုံး ပိုကောင်းသည်။ သို့သော် ကိုယ်ပိုင် trained V31 ကို တသမတ်တည်း မကျော်နိုင်သေးပါ။ လက်ရှိ reference အဖြစ် V31 ကို ဆက်ထားပြီး ပြင်ထားသော data pipeline ကို နောက် training အတွက် ထိန်းသိမ်းပါ။</p></div>
<p class="small">Study directories 100 ခုနှင့် summary / plan / combined-metric files 291 ခုကို inventory လုပ်ပြီး research branches 19 ခုကို အဓိက စုစည်းထားသည်။ Raw video frame အားလုံးကို လူကိုယ်တိုင် ကြည့်ပြီးကြောင်း မဆိုလိုပါ။</p>
<h2>၁။ ဘယ်နေရာမှာ ပြဿနာဖြစ်နေလဲ?</h2>
<div class="cards"><div class="card"><b>Detection coverage</b><p>GT လူအနီးတွင် သင့်လျော်သော box မထွက်လျှင် matching MLP သည် ထို box ကို ရွေး၍မရပါ။ Threshold လျှော့ခြင်းက ရှိပြီးသား weak box ကိုသာ ထုတ်နိုင်သည်။</p></div><div class="card"><b>Candidate eligibility</b><p>Box ရှိသော်လည်း IoU gate၊ gap scope သို့ lifecycle ကြောင့် candidate မဖြစ်လျှင် scorer က မစစ်နိုင်ပါ။ Gate ချဲ့သော်လည်း wrong candidate များ ပါလာနိုင်သည်။</p></div><div class="card"><b>Identity / assignment</b><p>Candidate ထဲတွင် ပါလာသော်လည်း လူပုံစံတူခြင်း၊ mixed crop၊ score အချိုးမညီခြင်းနှင့် track များ အပြိုင်လုခြင်းကြောင့် ID မှားနိုင်သည်။</p></div></div>
<p>ဒီအဆင့်သုံးခုကို သီးခြားစစ်ရသည်။ လက်ရှိအထောက်အထားဖြင့် “FN တစ်ခုတည်းပဲ ကျန်သည်” သို့မဟုတ် “error အားလုံး detector ကြောင့်ပဲ” ဟု မပြောနိုင်ပါ။</p>
<h2>၂။ အဓိကတွေ့ရှိချက် — မချိတ်သင့်တဲ့ နမူနာများ ပျောက်သွားခြင်း</h2>
<table><tr><th>Training data</th><th>Queries</th><th>No-match</th><th>Mixed-person contexts</th></tr><tr><td>မူလ V31 data</td><td>20,192</td><td>759 (3.76%)</td><td>396 (1.96%)</td></tr><tr><td>V49 thin data</td><td>15,023</td><td>26 (0.17%)</td><td>18 (0.12%)</td></tr></table>
<p><b>လွယ်လွယ်ပြောရလျှင်</b> — စာသင်ချိန်မှာ “ဒီလူကို ဒီ box နဲ့ ချိတ်ပါ” ဆိုသော နမူနာများကို အများကြီးပြပြီး၊ “ဒီထဲမှာ သူ မရှိဘူး၊ ဘယ်သူနဲ့မှ မချိတ်ပါနဲ့” ဆိုသော နမူနာများကို အလွန်နည်းနည်းပဲ ပြထားခြင်းဖြစ်သည်။ မှားသော candidate ကို လက်ခံသည့် ပြဿနာနှင့် ဆက်စပ်နိုင်သည်။</p>
<div class="callout warning">အကြောင်းရင်းကို အလွန်မချဲ့ဆိုပါနှင့်။ Dataset နှစ်ခုသည် negative count တင် ကွာခြားသည် မဟုတ်ပါ။ GT ownership label rule၊ mixed-crop filtering နှင့် rollout/state coverage ပါ ကွာသည်။ ဒီစမ်းသပ်မှုက <b>data pipeline တစ်ခုလုံး ပြန်ဖြည့်ခြင်း၏ အကျိုး</b> ကို ထောက်ခံသည်။ “759 အရေအတွက်တစ်ခုကြောင့်ပဲ” ဟု မသက်သေပြပါ။</div>
<h2>၃။ အခုတစ်ကြိမ် ဘာကို အမှန်တကယ် train လုပ်ခဲ့လဲ?</h2>
<table><tr><th>Arm</th><th>Training / model</th><th>ရည်ရွယ်ချက်</th></tr><tr><td>Thin fusion</td><td>596 trainable parameters; 15,023 contexts</td><td>Data နည်းသော control</td></tr><tr><td>Restored fusion</td><td>တူညီသော 596 parameters; 20,192 contexts</td><td>Architecture မပြောင်းဘဲ data pipeline ပြန်ဖြည့်ခြင်း</td></tr><tr><td>Bounded residual</td><td>V31 1,330 parameters ကို freeze; correction 554 parameters ကို train</td><td>ခိုင်မာသော model ကို စတင်ချိန်တွင် အတိအကျထိန်းပြီး အနည်းငယ်သာ ပြင်ကြည့်ခြင်း</td></tr></table>
<p>Arm တစ်ခုစီကို seeds သုံးခု၊ epoch 30၊ epoch တစ်ခုလျှင် draws 18,424၊ optimizer updates 4,320 ဖြင့် train လုပ်ထားသည်။ Thin နှင့် restored တွင် architecture၊ seed အလိုက် initial weights၊ frozen original scaler၊ optimizer နှင့် training budget တူသည်။ Data pool အရွယ်နှင့် ပါဝင်သော contexts မတူခြင်းသည် စမ်းသပ်လိုသော အပြောင်းအလဲ ဖြစ်သည်။</p>
<p>Checkpoint ကို MOT17-04/05/11 ၏ နောက်ပိုင်း development windows မှ scene-balanced cross-entropy ဖြင့် ရွေးထားသည်။ MOT17-09/13 နှင့် DanceTrack ရလဒ်ကို checkpoint ရွေးရာတွင် မသုံးပါ။ Evaluation အားလုံးတွင် detections၊ appearance features၊ original IoU gates နှင့် K4 recovery scope တူသည်။ အရင် expanded-gate experiments နှင့် တိုက်ရိုက် မပေါင်းနှိုင်းပါ။</p>
<h2>၄။ MOT17 ရလဒ် — ပြန်သုံးပြီးသား development windows</h2>
<p>MOT17-09/13 စုစုပေါင်း 636 frames ဖြစ်သည်။ အောက်ပါဇယားသည် seed သုံးခု၏ ပျမ်းမျှဖြစ်သည်။ IDF1 / HOTA မြင့်လေကောင်း၊ FP / FN / IDSW / Frag နည်းလေကောင်းသည်။</p>
'''+table('validation_development_half')+'''<img src="validation_development_half.png" alt="MOT development: six metrics, three-seed means">
<p>Restored fusion သည် thin control ကို seed သုံးခုစလုံး၏ metrics ခြောက်ခုလုံးတွင် ကျော်သည်။ V31 နှင့်ယှဉ်လျှင် IDSW / Frag ပျမ်းမျှလျော့သော်လည်း IDF1၊ HOTA နှင့် FN တို့တွင် မကျော်ပါ။ Residual သည် V31 ထက် IDF1 +0.091၊ HOTA +0.065 points ဝန်းကျင်သာ တက်ပြီး seed အလိုက် မတည်ငြိမ်ပါ။ Frag ပျမ်းမျှလည်း တိုးသည်။</p>
<h2>၅။ DanceTrack ရလဒ် — မြင်ပြီးသား data ဖြင့် stress diagnostic</h2>
<p>DanceTrack 0001 / 0002 / 0006 စုစုပေါင်း 3,108 frames ဖြစ်သည်။ ဤ sequences များကို V55 တွင် စမ်းပြီးဖြစ်သည်။ ထို့ကြောင့် ယခု စမ်းသပ်ချက်သည် <b>independent confirmation အသစ် မဟုတ်ပါ</b>။ ယခု training နှင့် checkpoint selection အတွက် ဒီ labels မသုံးထားပါ။</p>
'''+table('observed_transfer')+'''<img src="observed_transfer.png" alt="Already observed DanceTrack diagnostic: six metrics, three-seed means">
<p>ဒီနေရာမှာလည်း restored fusion က thin control ကို seed သုံးခုစလုံး၏ metrics ခြောက်ခုလုံးတွင် ကျော်သည်။ သို့သော် V31 ကို အစားထိုးသင့်ကြောင်း မပြနိုင်သေးပါ။ <b>Residual သည် V31 ထက် IDF1 နှင့် HOTA နှစ်ခုလုံး seed သုံးခုစလုံး ကျသည်။</b> MOT မှ အနည်းငယ်တက်လာသည့် ကိန်းဂဏန်းကိုသာကြည့်ပြီး solution ဟု မရွေးသင့်ပါ။</p>
<h2>၆။ Model architecture နှင့် backpropagation ကို ရိုးရိုးရှင်းရှင်း</h2>
<pre>Video frame → fixed YOLO detection boxes
                      ↓
       own Kalman prediction + candidate gates
                      ↓
 geometry / gap / uncertainty + fixed OSNet appearance
                      ↓
         own learned association network
        candidate scores + no-match score
                      ↓
      own Hungarian assignment + lifecycle → IDs

Training only:
 GT identity → candidate / no-match target
             → cross-entropy loss
             → backward() → AdamW → association weights update</pre>
<p><b>V31:</b> candidate နှင့် track context ကို လက်ခံပြီး candidate score၊ no-match score ထုတ်သော ကိုယ်ပိုင် trained neural ranker ဖြစ်သည်။ YOLO နှင့် OSNet ကို ဒီစမ်းသပ်မှုအတွင်း မပြောင်းပါ။ Association model ကို train လုပ်ခြင်းလည်း backpropagation model training ဖြစ်သည်။</p>
<p><b>Fusion:</b> motion head၊ appearance head၊ gate နှင့် no-match head ပါသည်။ ယခု motion head တွင် geometry / IoU / uncertainty features ပါသော်လည်း professor diagram ထဲက explicit Mahalanobis distance feature အားလုံးကို အတိအကျထည့်ပြီးဟု မဆိုလိုပါ။ Mahalanobis ကို candidate gate experiment တွင် သီးခြားစမ်းထားသည်။</p>
<pre>L = −log[ exp(s_correct) / (exp(s_no-match) + Σ exp(s_candidate)) ]
Residual: s_new = s_V31 + δ
δ = 0.25 × sigmoid(g(query)) × tanh(h(pair, query))
|δ| ≤ 0.25</pre>
<p>GT အရ မှန်သော candidate မရှိလျှင် no-match ကို target ထားသည်။ မသေချာသော candidate labels ကို loss ထဲ မထည့်ပါ။ Residual ကို စတင်ချိန် δ = 0 ဖြစ်အောင်ထားသည်။ ဒီ bound က local score ပြောင်းလဲမှုကိုသာ ကန့်သတ်သည်။ Score အနည်းငယ်ပြောင်းခြင်းက assignment နှင့် အနာဂတ် track history ကို ပြောင်းနိုင်၍ tracking အမြဲပိုကောင်းမည်ဟု အာမမခံပါ။</p>
<h2>၇။ လုပ်ခဲ့သမျှ 19 research branches — ဘာသင်ခန်းစာရသလဲ?</h2>
<p>Detector၊ scenes၊ evaluator နှင့် gate protocol မတူသော experiments များကို leaderboard တစ်ခုထဲ မပေါင်းထားပါ။ အောက်တွင် သက်ဆိုင်ရာ source ကို ချိတ်ထားသည်။</p><div class="scroll"><table><tr><th>#</th><th>Experiment / scope</th><th>ရှင်းလင်းသော သင်ခန်းစာ</th></tr>'''+history+'''</table></div>
<h2>၈။ အခု ဘာကို solution အဖြစ် ရွေးသင့်သလဲ?</h2>
<ol><li><b>လက်ရှိ reference — own trained V31 ကို ဆက်ထားပါ။</b> လက်ရှိစမ်းထားသော model အသစ်က အားလုံးထက်ပိုကောင်းကြောင်း မပြနိုင်သေးပါ။ V31 သည် professor တောင်းထားသော ကိုယ်ပိုင် neural association module ရှိပြီးသား ဖြစ်သည်။</li>
<li><b>အတည်ပြုနိုင်သော repair — training data coverage ကို မပျောက်စေပါနှင့်။</b> Diverse rollouts၊ no-match၊ rival-person နှင့် mixed/uncertain situations ကို audit လုပ်ပြီး ထိန်းထားပါ။ မသေချာသော crop ကို မှားသော negative label အဖြစ် အတင်းမသတ်မှတ်ပါနှင့်။</li>
<li><b>Residual model ကို လောလောဆယ် မမြှင့်တင်ပါနှင့်။</b> MOT တိုးတက်မှုသေးပြီး DanceTrack identity metrics ကျသည်။ Epoch ပိုတိုးခြင်းကို ယခုရလဒ်က မထောက်ခံပါ။</li>
<li><b>နောက် training ကို strong V31 ၏ failure များမှ စပါ။</b> Missed-but-available true candidate၊ rival identity၊ no-match၊ gallery contamination နှင့် gate-excluded ကို ခွဲ၍ training split မှသာ စုပါ။ အားနည်းသော fusion ၏ errors များကိုပဲ အများကြီးစုခြင်း မလုပ်ပါနှင့်။</li>
<li><b>Static CE နှင့် closed-loop tracking နှစ်ခုလုံး စစ်ပါ။</b> Train split → development tracking selection → model / threshold / epoch lock → မသုံးဖူးသော labeled sequences ကို တစ်ကြိမ်စမ်းခြင်း လုပ်ပါ။ မြင်ပြီးသား DanceTrack ကို independent test ဟု ထပ်မခေါ်ပါနှင့်။</li></ol>
<div class="callout warning"><b>မပြေလည်သေးသောအပိုင်း</b><p>V31 ကို တသမတ်တည်း ကျော်သော model အသစ် မရသေးပါ။ Legacy V31 labels နှင့် strict thin labels တို့ထဲ ဘယ် label rule ပိုကောင်းသလဲကို count / state coverage တူအောင် ထပ်ခွဲစမ်းမှ သိနိုင်မည်။ Data restoration သည် လက်ရှိသက်သေပြနိုင်သော ပြင်ဆင်ချက်ဖြစ်ပြီး universal best tracking solution မဟုတ်ပါ။</p></div>
<h2>၉။ Professor ကို ပြောနိုင်သည့် အနှစ်ချုပ်</h2>
<p>“အရင် experiments အားလုံးကို ပြန်စစ်တဲ့အခါ architecture ပြောင်းသလို training contexts နဲ့ label policy ပါ ပြောင်းသွားတာ တွေ့ခဲ့ပါတယ်။ မူလ 759 no-match contexts က အသစ်မှာ 26 ပဲကျန်ခဲ့ပါတယ်။ ဒါကြောင့် architecture၊ initialization နဲ့ training budget တူတူထားပြီး data pipeline ကို ပြန်ဖြည့်စမ်းခဲ့ပါတယ်။ MOT နဲ့ မြင်ပြီးသား DanceTrack နှစ်ခုလုံးမှာ seed သုံးခုစလုံး metrics ခြောက်မျိုးလုံး control ထက် ပိုကောင်းလာပါတယ်။ ဒါပေမယ့် မူလကိုယ်ပိုင် V31 ကို တသမတ်တည်း မကျော်သေးလို့ အခု V31 ကို reference ထားပါတယ်။ Residual correction ကလည်း transfer မှာ ကျသွားလို့ မရွေးထားပါဘူး။ နောက်တစ်ဆင့်မှာ strong model ရဲ့ မှားချိတ်မှုနဲ့ မချိတ်သင့်တဲ့ နမူနာတွေကို ပိုမှန်ကန်စွာ စုဆောင်းပြီး training နဲ့ closed-loop validation ကို ချိတ်သွားပါမယ်။”</p>
<h2>၁၀။ စစ်ဆေးထားသော evidence နှင့် ပြန်ကြည့်ရန် files</h2>
<p>Training 9 runs ပြည့်စုံသည်။ Gradient များ အမှန်တကယ်ရောက်ပြီး weight updates ဖြစ်သည်။ Residual unit tests 3 ခု passed; zero-initialized policy သည် မူလ output နှင့် 6 full-sequence replay များတွင် byte-exact တူသည်။ Inference အတွင်း GT မသုံး၊ model weights မပြောင်းပါ။ Seed သုံးခုသည် significance proof မဟုတ်ပါ။ Confidence interval သို့ independent superiority ကို မကြေညာပါ။</p>
<ul><li><a href="seed_means.csv">Scope ခွဲထားသော seed means</a> · <a href="comparison_checks.json">Seed တစ်ခုချင်း paired checks</a></li><li><a href="training_verification.csv">9-run training verification</a> · <a href="inference_checks.json">Inference checks</a></li><li><a href="research_ledger.csv">Research ledger 19 branches</a> · <a href="study_inventory.csv">Full inventory</a> · <a href="data_support_audit.csv">Data support audit</a></li><li><a href="plan.json">Locked experiment plan</a> · <a href="solution_decision.json">Machine-readable decision</a></li><li><a href="tracking/validation_development_half/combined_metrics.csv">MOT raw combined results</a> · <a href="tracking/observed_transfer/combined_metrics.csv">DanceTrack raw combined results</a></li></ul>
<p class="small">Professor feedback mapping source: /Users/yaminmyataung/Downloads/0003.pdf, page 1. Focus: identity association, adaptive fusion, candidate eligibility, actual backpropagation. This report distinguishes a proposed architecture from features actually implemented.</p>
</main></html>'''
(OUT/'report_my.html').write_text(report)
assert len(ledger)==19 and len(budget)==9
print(json.dumps(means,indent=2));print('REPORT COMPLETE:',OUT/'report_my.html')

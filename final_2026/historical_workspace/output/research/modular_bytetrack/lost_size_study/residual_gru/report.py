"""Readable Burmese research report, actual metrics only, portable figures."""
import csv,html,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as a


def table(rows,columns,formats=None):
    formats=formats or {}
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(formats.get(c,lambda v:str(v))(r[c]))+'</td>' for c in columns)+'</tr>' for r in rows)+'</tbody></table></div>'


def main():
    checks=json.loads((a.OUT/'checks.json').read_text());assert checks['models_trained']==21
    rows=a.read(a.OUT/'combined_metrics.csv');fits=a.read(a.OUT/'training_summary.csv');per=a.read(a.OUT/'metrics.csv');data=json.loads((a.OUT/'data_checks.json').read_text());base=rows[0]
    numeric=['IDF1','HOTA','FP','FN','IDSW','Frag']
    for row in rows+per:
        for k in numeric:row[k]=float(row[k])
    def label(v):
        if v=='F1_reference':return 'F1 baseline'
        return v.replace('Residual_s20261130','Seed 1').replace('Residual_s20261201','Seed 2').replace('Residual_s20261202','Seed 3').replace('_validation_gain',' / inner-selected').replace('_gain1',' / gain 1')
    fig,axes=plt.subplots(2,2,figsize=(13,9));colors=['#153d4f']+['#148b87','#8f6bbc']*3
    for ax,key in zip(axes.flat,['IDF1','HOTA','IDSW','FN']):
        values=[r[key] for r in rows];ax.scatter(values,np.arange(len(rows)),c=colors,s=70);ax.set_yticks(np.arange(len(rows)),[label(r['variant']) for r in rows]);ax.set_ylim(-.6,len(rows)-.4)
        ax.invert_yaxis();ax.set_title(key+(' (higher better)' if key in ['IDF1','HOTA'] else ' (lower better)'),loc='left',fontweight='bold')
        if key in ['IDF1','HOTA']:ax.set_xlim(min(values)-.25,max(values)+.35)
        else:ax.set_xlim(max(0,min(values)*.96),max(values)*1.04)
        ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
        for yi,v in enumerate(values):ax.text(v,yi,f' {v:.3f}' if key in ['IDF1','HOTA'] else f' {int(v)}',va='center',fontsize=8)
    fig.suptitle('Residual GRU / 7 MOT17 windows / 2,652 frames / zoomed axes',fontsize=14,fontweight='bold');fig.tight_layout();fig.savefig(a.OUT/'comparison.png',dpi=150);plt.close(fig)
    selected=[r for r in rows if 'validation_gain' in r['variant']];primary=[r for r in rows if 'gain1' in r['variant']]
    summary=[]
    for name,group in [('F1 baseline',[base]),('Residual GRU gain 1',primary),('Residual GRU inner-selected gain',selected)]:
        r=dict(model=name)
        for k in numeric:
            values=[q[k] for q in group];r[k]=f'{np.mean(values):.3f} [{min(values):.3f}, {max(values):.3f}]'
        summary.append(r)
    compact=[]
    for r in rows:
        compact.append(dict(model=label(r['variant']),**{k:r[k] for k in numeric}))
    formats={k:(lambda v:f'{v:.3f}') for k in ['IDF1','HOTA']};formats.update({k:(lambda v:str(int(v))) for k in ['FP','FN','IDSW','Frag']})
    gain_counts={str(g):sum(float(f['selected_gain'])==g for f in fits) for g in a.GAINS};zero_epochs=sum(int(f['best_epoch'])==0 for f in fits)
    regress=a.read(a.OUT/'outer_regression.csv');regsummary=[]
    for seed in a.SEEDS:
        q=[r for r in regress if int(r['seed'])==seed];old=np.mean([float(r['zero_SmoothL1']) for r in q]);new=np.mean([float(r['learned_SmoothL1']) for r in q])
        regsummary.append(dict(seed=seed,lost_samples=len(q),F1_zero_residual_loss=f'{old:.6f}',learned_residual_loss=f'{new:.6f}',relative_reduction_pct=f'{100*(old-new)/old:.2f}'))
    scene_rows=[]
    for scene in sorted(set(r['sequence'] for r in per)-{'COMBINED_SEQ'}):
        old=next(r for r in per if r['sequence']==scene and r['variant']=='F1_reference')
        for mode in ['gain1','validation_gain']:
            group=[r for r in per if r['sequence']==scene and r['variant'].endswith('_'+mode)]
            scene_rows.append(dict(scene=scene.replace('-FRCNN',''),mode=mode,
                delta_IDF1=f"{np.mean([r['IDF1'] for r in group])-old['IDF1']:+.3f}",delta_HOTA=f"{np.mean([r['HOTA'] for r in group])-old['HOTA']:+.3f}",
                delta_IDSW=f"{np.mean([r['IDSW'] for r in group])-old['IDSW']:+.2f}",delta_FN=f"{np.mean([r['FN'] for r in group])-old['FN']:+.2f}"))
    higher=sum(r['IDF1']>base['IDF1'] and r['HOTA']>base['HOTA'] for r in rows[1:])
    outcome=f"စမ်းသပ်ထားတဲ့ neural variant ၆ ခုထဲမှာ IDF1 နဲ့ HOTA နှစ်ခုလုံး F1 ထက်မြင့်တဲ့ variant {higher} ခု ရှိပါတယ်။"
    gain1idf=np.mean([r['IDF1'] for r in primary]);selidf=np.mean([r['IDF1'] for r in selected])
    statement='ဒီ pilot မှာ residual GRU ကို ထည့်ခြင်းက အကျိုးရှိနိုင်တဲ့ အထောက်အထားရပါတယ်။ သို့သော် independent data ပေါ်မှာ ထပ်စစ်ဖို့ လိုပါတယ်။' if gain1idf>base['IDF1'] and selidf>base['IDF1'] else 'ဒီ pilot တစ်ခုတည်းနဲ့ residual GRU က F1 ထက်ပိုကောင်းတယ်လို့ မကောက်ချက်ချနိုင်သေးပါ။ Seed၊ gain နဲ့ scene အလိုက် ရလဒ်ကို အတူကြည့်ရပါမယ်။'
    content=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Residual GRU + Own Tracker — Burmese research report</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#edf3f4;color:#193641;font:16px/1.95 'Myanmar MN','Noto Sans Myanmar',sans-serif}}main{{max-width:1120px;margin:auto;padding:40px 24px}}header{{background:#153d4f;color:white;padding:36px;border-radius:24px}}h1{{font-size:30px;line-height:1.6}}h2{{font-size:23px;color:#116b70}}section{{background:white;margin:22px 0;padding:28px;border-radius:20px}}p{{max-width:920px}}.tag{{color:#8be0d0}}.callout{{background:#e6f5f1;border-left:5px solid #148b87;padding:18px}}.eq{{background:#f0f3fa;padding:20px;font:16px/2 monospace;overflow:auto}}table{{border-collapse:collapse;min-width:700px;width:100%;font:14px/1.6 sans-serif}}th,td{{padding:12px;text-align:right;border-bottom:1px solid #dae5e6}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf6f5}}.scroll{{overflow:auto}}img{{max-width:100%;height:auto}}a{{color:#0d727d}}small{{color:#52717c}}@media print{{body{{background:white}}section{{break-inside:avoid}}main{{padding:0}}}}</style><main>
    <header><div class="tag">OWN MODULAR TRACKER · NEURAL MOTION PILOT · 30 NOV 2026</div><h1>F1 + Residual GRU<br>ပျောက်သွားတဲ့ track ကို ဘယ်နေရာမှာ ပြန်ရှာမလဲ?</h1><p>GRU ကို “ဒီ detection က လူတူလား” ဆိုတဲ့ veto gate အစား၊ lost track ရဲ့ matching box center နဲ့ size ပြင်ဆင်ဖို့ သင်ပေးတဲ့ စမ်းသပ်မှုပါ။</p></header>
    <section><h2>၁။ ရလဒ်ကို အရင်ကြည့်မယ်</h2><div class="callout">{outcome}<br>{statement}</div><p>F1 ဆိုတာ ဒီ project ရဲ့ baseline variant နာမည်ပါ။ IDF1 metric နဲ့ မတူပါ။ အောက်ပါရလဒ်အားလုံးက တူညီတဲ့ cached YOLOv8n detections ကို သုံးပါတယ်။</p>{table(compact,['model']+numeric,formats)}<img src="comparison.png" alt="Actual baseline and residual GRU metrics"></section>
    <section><h2>၂။ Model ဘာလုပ်သလဲ?</h2><p>F1 မှာ lost track ရဲ့ center ကို Kalman က ခန့်မှန်းပြီး width/height ကို နောက်ဆုံးတွေ့ခဲ့တဲ့ box size အတိုင်း ထိန်းထားပါတယ်။ GRU က ဒီ reference box ကို အနည်းငယ် ရွှေ့၊ ချဲ့၊ ချုံ့ဖို့ residual ၄ ခု ထုတ်ပါတယ်။</p><div class="eq">Last 5 observations [5 × 6] → GRU (hidden 16)<br>GRU hidden [16] + current KF context [13] → Linear 32 → ReLU → Linear 4<br>Output: [δx, δy, δlogw, δlogh] · 2,244 trainable parameters<br><br>cx_new = cx_F1 + gain × δx × last_width<br>cy_new = cy_F1 + gain × δy × last_height<br>w_new = last_width × exp(gain × δlogw)<br>h_new = last_height × exp(gain × δlogh)</div><p><b>လွယ်တဲ့ ဥပမာ:</b> နောက်ဆုံး width 50၊ height 150 ရှိပြီး GRU က δx=0.10၊ δy=−0.02၊ δlogw=0.05၊ δlogh=0 လို့ထုတ်ရင် gain=1 မှာ center ကို ညာဘက် 5 pixels၊ အပေါ်ဘက် 3 pixels ရွှေ့ပါတယ်။ Width က 52.56 ခန့်၊ height က 150 အတိုင်း ရှိပါတယ်။ ဒါက ရှင်းပြဖို့ ဥပမာဖြစ်ပြီး experiment မှာတိုင်းထားတဲ့ case မဟုတ်ပါ။</p><p>Center correction ကို နောက်ဆုံး box width/height တစ်ဆအတွင်း၊ size ratio ကို 0.5–2 အတွင်း ကန့်သတ်ထားပါတယ်။ Correction ကို confirmed ဖြစ်ပြီး အရင်ကတည်းက lost ဖြစ်နေတဲ့ track အတွက်သာ သုံးပါတယ်။ Active track၊ tentative track တွေကို မပြင်ပါ။</p></section>
    <section><h2>၃။ Network မြင်တဲ့ input</h2><p>History တစ်ခုမှာ နောက်ဆုံး box နဲ့ နှိုင်းထားတဲ့ center x/y၊ log width/height ratio၊ detector score၊ observation age ပါပါတယ်။ လက်ရှိ context မှာ Kalman center/size/velocity၊ uncertainty P မှ standard deviations၊ gap၊ last score နဲ့ history length ပါပါတယ်။</p><p>Current detection candidate ကို network input မပေးပါ။ GT identity၊ current GT box၊ future frame တွေကို runtime input မပေးပါ။ ဒါကြောင့် ဒီ GRU က <b>လူကို appearance နဲ့ ခွဲတဲ့ identity model မဟုတ်ပါ</b>။ ဘယ်နေရာမှာ ရှာသင့်သလဲဆိုတာကိုသာ ကူညီပါတယ်။</p></section>
    <section><h2>၄။ ဘာကို ပြောင်းပြီး ဘာတွေကို ထိန်းထားသလဲ?</h2><p>ပြောင်းတာက lost-track <b>matching geometry</b> တစ်ခုတည်းပါ။ Detection cache၊ high/low thresholds .60/.10၊ IoU gates .30/.50၊ own Hungarian objective၊ birth/confirmation/lifecycle rules တွေ တူပါတယ်။ Kalman prediction/update equations နဲ့ measurement noise ကို မပြင်ပါ။ ပြင်ထားတဲ့ geometry ကြောင့် match ရွေးချယ်မှု ပြောင်းရင် နောက်ပိုင်း Kalman state ကလည်း သဘာဝအတိုင်း ပြောင်းနိုင်ပါတယ်။</p><p>Output box က matched detection ရဲ့ raw box ပါ။ GRU က detector အသစ် မဖန်တီးပါ။ Detection မရှိရင် လူကို output ထုတ်နိုင်မယ်လို့ မယူဆပါနဲ့။</p><div class="callout">Zero correction နဲ့ scene ၇ ခုလုံး ပြန် run လုပ်တဲ့အခါ F1 output file နဲ့ byte-for-byte တူပါတယ်။ Unit test မှာ frame 150 ခုအတွက် output + Kalman x/P တူကြောင်း စစ်ထားပါတယ်။</div></section>
    <section><h2>၅။ Training / validation ကို ဘယ်လိုခွဲထားသလဲ?</h2><p>ယခင်လေ့လာထားပြီးသား MOT17 half-validation windows ၇ ခု၊ စုစုပေါင်း 2,652 frames သုံးပါတယ်။ Outer test တစ်scene၊ inner validation နှစ်scene၊ training လေးscene ခွဲပြီး ၇ folds × seeds ၃ ခု = <b>တကယ် train ထားတဲ့ GRU ၂၁ ခု</b> ရှိပါတယ်။ Normalization ကို training samples မှာသာတွက်ပါတယ်။</p><p>GT geometry ကို offline training target အဖြစ်သာ သုံးပါတယ်။ Last observation မှာ CLEAR match ရှိပြီး recent matches အနည်းဆုံး ၂ ခုက လူတစ်ယောက်တည်းကို ပြထားမှ label ပေးပါတယ်။ လက်ရှိ GT visibility ≥0.30 ရှိတဲ့ marked pedestrian ကိုသာ သင်ပေးပါတယ်။ ဒါကြောင့် fully hidden လူတိုင်းရဲ့ trajectory ကို သင်ပြီးပြီလို့ မဆိုနိုင်ပါ။</p><p>Collected samples = <b>{data['samples']:,}</b>: active {data['active_samples']:,}၊ actual-lost {data['lost_samples']:,}။ Training မှာ actual-lost samples အားလုံးနဲ့ track တစ်ခုလျှင် active samples အများဆုံး ၅ ခုသာယူပြီး active total ကို lost count ရဲ့ ၄ ဆထက် မကျော်စေပါ။ Active/lost groups ကို loss weight တူညီတဲ့ total mass ပေးထားပါတယ်။</p><p>AdamW lr .001၊ batch 64၊ max 150 epochs၊ patience 20၊ SmoothL1 + residual regularization .001 သုံးပါတယ်။ Early stopping ကို inner-validation lost samples မှာ ရွေးပါတယ်။ Zero-output epoch 0 ကိုပါ checkpoint candidate အဖြစ်ထားပြီး ရွေးခံရတဲ့ zero checkpoint က {zero_epochs}/21 ခုပါ။</p></section>
    <section><h2>၆။ Gain ရွေးချယ်မှု</h2><p>gain 0 / .25 / .50 / 1 ကို inner-validation scene နှစ်ခုမှာ whole-sequence tracking ပြန် run ပြီး combined IDF1၊ ထို့နောက် HOTA၊ IDSW နဲ့ tie-break လုပ်ပါတယ်။ Outer test scene နဲ့ gain မရွေးပါ။ gain 0 ရွေးရင် <b>network correction ကို ပိတ်ထားတာ</b> ဖြစ်လို့ neural improvement လို့ မခေါ်ပါ။</p><div class="eq">Selected gains across 21 folds × seeds: {html.escape(str(gain_counts))}</div><p>gain1 က correction အပြည့်သုံးထားတဲ့ primary comparison ပါ။ validation_gain က training/validation procedure အပါအဝင် model variant တစ်ခုပါ။ Seed ၃ ခုကို စမ်းပြီး အကောင်းဆုံး seed တစ်ခုတည်းကို မရွေးထားပါ။</p>{table(summary,['model']+numeric)}<small>Mean [min,max] across 3 seeds. ဒါက confidence interval မဟုတ်ပါ။ Frame chunk IDF1/HOTA ကို ပျမ်းမျှမယူထားပါ။ Metric combiners နဲ့ whole-sequence scores တွက်ထားပါတယ်။</small></section>
    <section><h2>၇။ Geometry loss ကောင်းတာနဲ့ ID ကောင်းတာ မတူပါ</h2>{table(regsummary,['seed','lost_samples','F1_zero_residual_loss','learned_residual_loss','relative_reduction_pct'])}<p>ဒီ loss က outer test ရဲ့ baseline F1 rollout မှာ label ရနိုင်တဲ့ lost samples အတွက်သာပါ။ Closed-loop NN tracker က trajectory ပြောင်းသွားရင် input distribution ကလည်း ပြောင်းနိုင်ပါတယ်။ Geometry ကို GT နီးအောင်ပြင်နိုင်ပေမယ့် အနီးအနားလူတစ်ယောက်ရဲ့ box ကို ယူမိနိုင်လို့ IDF1/HOTA/IDSW ကို သီးခြားစစ်ရပါတယ်။</p></section>
    <section><h2>၈။ Scene တစ်ခုချင်းမှာ ဘယ်လိုပြောင်းသလဲ?</h2>{table(scene_rows,['scene','mode','delta_IDF1','delta_HOTA','delta_IDSW','delta_FN'])}<small>Baseline F1 မှ ကွာခြားချက်၊ seed ၃ ခုရဲ့ mean။ IDF1/HOTA အတွက် + ကောင်း၊ IDSW/FN အတွက် − ကောင်းပါတယ်။</small><p>Raw per-frame FP/FN/IDSW ကို <a href="frame_audit.csv">frame_audit.csv</a> မှာ၊ လူ ID ပြောင်းတဲ့ original frame နဲ့ old/new track ကို <a href="IDSW_events.csv">IDSW_events.csv</a> မှာ ကြည့်နိုင်ပါတယ်။</p></section>
    <section><h2>တကယ့် ID-switch examples နှစ်ခု</h2><p>အောက်မှာ seed 2 / gain 1 ကို ရှင်းပြရန်သာ ပြထားပါတယ်။ Model ရွေးချယ်ဖို့ ဒီ test cases တွေကို မသုံးထားပါ။ Green က GT၊ blue က CLEAR-matched output ပါ။</p><p><b>Scene 09 / GT11:</b> Baseline မှာ local frame 204 တွင် ဖြစ်တဲ့ ID switch ကို ဒီ GRU run မှာ မဖြစ်တော့ပါ။ ဒီ case က အကျိုးရှိတဲ့ ဥပမာပါ။</p><img src="event_avoided.jpg" alt="GT11 before and after actual evaluated identity event"><p><b>Scene 05 / GT38:</b> Local frame 26 တွင် GRU version မှာ ID switch အသစ် ဖြစ်ပါတယ်။ Motion correction ထည့်တာက identity အမြဲမှန်စေမှာ မဟုတ်ကြောင်း ပြပါတယ်။</p><img src="event_introduced.jpg" alt="GT38 newly introduced ID switch"><p>ဒီ seed မှာ F1-only switch events ၆ ခု၊ GRU-only events ၃ ခု ရှိပါတယ်။ ဒါကို “လူ ၆ ယောက်ကို အပြီးပြန်ကယ်နိုင်ခဲ့တယ်” လို့ မပြောသင့်ပါ။ ဥပမာ GT98 ရဲ့ switch က frame 402 မှ 417 ကို နောက်ကျသွားတာ ဖြစ်ပါတယ်။ Net IDSW 78 → 75 ဆိုတာ event count ကွာခြားချက်ပါ။</p><p><a href="illustrative_case_matches.csv">Exact GT / track / frame / IoU audit</a></p></section>
    <section><h2>၉။ Professor ကို သဘာဝကျကျ ပြောနိုင်တဲ့ အကျဉ်း</h2><p>“ဆရာ၊ အရင် neural models တွေက matching pair ကို လက်ခံမလား ပယ်မလားဆိုတဲ့ task ကို သင်ခဲ့တာပါ။ ဒီတစ်ခါ GRU ကို lost track ရဲ့ center နဲ့ size correction ခန့်မှန်းဖို့ သင်ပေးခဲ့ပါတယ်။ Detector နဲ့ tracking rules ကို ထိန်းထားပြီး network zero-output ဖြစ်ရင် baseline နဲ့ တိတိကျကျတူကြောင်း စစ်ထားပါတယ်။ ၇ scene ခွဲပြီး seed ၃ ခုနဲ့ train/evaluate လုပ်ထားပါတယ်။ {statement}”</p><p>ဒီစမ်းသပ်မှုက professor ပြောတဲ့ own modules + neural tracking process ကို စမ်းသပ်တဲ့ scope ထဲမှာ ပါပါတယ်။ Joint detection/tracking network အသစ် သို့မဟုတ် official ByteTrack score လို့ မဖော်ပြရပါ။</p></section>
    <section><h2>၁၀။ ကန့်သတ်ချက်နဲ့ နောက်တစ်ဆင့်</h2><p>Scene တွေကို အရင်ကကြည့်ထားပြီးသားဖြစ်လို့ pristine holdout မဟုတ်ပါ။ Actual lost supervision က 454 samples သာရှိပြီး source owner ကို ယုံကြည်စွာ label ပေးနိုင်တဲ့ subset သာပါ။ Appearance မရှိလို့ လူနှစ်ယောက် နီးကပ်တဲ့ wrong match ကို motion တစ်ခုတည်းနဲ့ အမြဲမဖြေရှင်းနိုင်ပါ။ Statistical significance မတင်ပြထားပါ။</p><p>ဒီ result အပေါ် မူတည်ပြီး seed တည်ငြိမ်မှု၊ scene-wise failure cases နဲ့ independent scene evaluation ကို အရင်ဆုံး စစ်သင့်ပါတယ်။ Architecture ပိုကြီးခြင်း၊ training epochs ပိုများခြင်း တစ်ခုတည်းက အဖြေဖြစ်မယ်လို့ မယူဆပါနဲ့။</p></section>
    <section><h2>Files / reproducibility</h2><p><a href="plan.json">Frozen protocol</a> · <a href="checks.json">Final checks</a> · <a href="training_summary.csv">21 training summaries</a> · <a href="validation_gains.csv">Inner-only gain selection</a> · <a href="combined_metrics.csv">Combined metrics</a> · <a href="metrics.csv">Scene metrics</a> · <a href="residual_gru_checkpoints.zip">21 checkpoints + source</a></p><p>Run: prepare.py → train.py → report.py. ယခင် core / studies ကို overwrite မလုပ်ထားပါ။</p></section></main></html>'''
    (a.OUT/'report_my.html').write_text(content)
    with zipfile.ZipFile(a.OUT/'residual_gru_checkpoints.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.MODELS.glob('*.pt')):z.write(p,'models/'+p.name)
        for p in sorted(a.HERE.glob('*.py')):z.write(p,'source/'+p.name)
        for p in [a.STUDY/'size_tracker.py',a.STUDY/'matching_geometry.py',a.PROJECT/'kalman.py',a.PROJECT/'assignment.py',a.PROJECT/'ambiguity_recovery/ambiguity.py']:
            z.write(p,'source/reference_core/'+p.name)
        for name in ['plan.json','checks.json','training_summary.csv','combined_metrics.csv','validation_gains.csv','data_checks.json']:
            z.write(a.OUT/name,'results/'+name)
    print(outcome,statement);print('REPORT',a.OUT/'report_my.html')


if __name__=='__main__':main()

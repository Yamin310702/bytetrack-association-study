"""Burmese explanation of the remaining-error audit and single active-first test."""
import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))

def main():
    old=next(r for r in read('priority_metrics.csv') if r['sequence']=='COMBINED_SEQ' and r['variant']=='confirmed_first_score')
    new=next(r for r in read('active_first_metrics.csv') if r['sequence']=='COMBINED_SEQ')
    check=json.loads((OUT/'active_first_checks.json').read_text());assert check['active_eligible_conflicts']==35
    patterns=[r for r in read('remaining_IDSW_patterns.csv') if r['method']=='confirmed_first_score']
    assert sum(int(r['count']) for r in patterns)==243
    aggregate={s:sum(int(r['count']) for r in patterns if r['pattern'].startswith(s+'__')) for s in ('active','retained_lost','expired')}
    assert aggregate==dict(active=125,retained_lost=90,expired=28)
    fragment_changes=[r for r in read('fragmentation_changes_by_GT.csv') if r['sequence']=='MOT17-02-FRCNN']
    assert sum(int(r['delta']) for r in fragment_changes)==6
    plan=json.loads((OUT/'active_first_plan.json').read_text())
    assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==v for f,v in plan['sources'].items())
    metrics=[]
    for label,r in [('Confirmed priority + score',old),('Active → lost → tentative',new)]:
        metrics.append([label,*[f'{int(r[k]):,}' for k in ('FP','FN','IDSW','Frag')],f"{float(r['IDF1']):.4f}",f"{float(r['HOTA']):.4f}"])
    text=['ကျန်သော IDSW / fragmentation ကို ဘယ်လိုဖြေရှင်းမလဲ?',
        'တူညီသော MOT detector input နှင့် MOT17 half-val frames 2,652 ခုကိုသာ သုံးသည်။ Detector၊ threshold၊ Kalman Q/R နှင့် low matching မပြောင်းပါ။',
        'ပထမဦးစွာ လက်ရှိ refined tracker ၏ IDSW 243 ခုကို offline CLEAR GT association နှင့် raw track-export history ဖြင့် ခွဲသည်။ GT ကို tracking ဆုံးဖြတ်ချက်ထဲ မသုံးပါ။',
        'ယခင် track active ဖြစ်နေစဉ် ID ပြောင်း: 125 ခု',
        'ယခင် track retained-lost ဖြစ်နေစဉ် ID ပြောင်း: 90 ခု',
        'ယခင် track expire ဖြစ်ပြီး ID ပြောင်း: 28 ခု',
        'ဒီ state patterns များသည် physical cause တစ်ခုတည်းအဖြစ် သက်သေမဟုတ်ပါ။',
        '', 'စမ်းသပ်ထားသော ပြင်ဆင်ချက်',
        'မူလ confirmed-first အုပ်စုတွင် active နှင့် retained-lost confirmed tracks ကို အတူတူ high matching လုပ်သည်။',
        'Active GT track အစား lost track က ID ယူသွားသော IDSW 40 ခု ရှိသည်။ 35 ခုတွင် ယခင် active ID က selected high box နှင့် IoU .30 ပြည့်သော eligible edge ရှိခဲ့သည်။',
        'ပြင်ဆင်ချက်: high-stage matching ကို active confirmed → retained lost confirmed → tentative အစဉ်လိုက်လုပ်သည်။ IoU × score reward နှင့် hard thresholds ကို မပြောင်းပါ။',
        'Method | FP | FN | IDSW | Frag | IDF1 | HOTA',*[' | '.join(r) for r in metrics],
        'ပြောင်းလဲမှု: FP -3၊ FN +86၊ IDSW -13၊ Frag -21၊ IDF1 -0.0982 points၊ HOTA -0.6260 points။',
        'ID stability metric နှစ်ခုကို လျှော့နိုင်သော်လည်း missing observations နှင့် aggregate score တို့ အနည်းငယ်ဆိုးလာသည်။ အားလုံးအတွက်အကောင်းဆုံး solution ဟု မသတ်မှတ်ပါ။',
        '', 'Fragmentation ပိုတိုးခဲ့သော scene ကို ခွဲကြည့်ခြင်း',
        'ယခင် confirmed-priority+score ပြင်ဆင်မှု၏ +5 overall Frag သည် MOT17-02 တွင် +6၊ MOT17-04 တွင် -1 ဖြစ်ခြင်းမှ လာသည်။',
        *[f"MOT17-02 GT {r['gt_id']}: baseline {r['baseline_frag']} → refined {r['refined_frag']} (delta {int(r['delta']):+d})" for r in fragment_changes],
        'ဒီ GT များနှင့် gap resume frames ကို remaining_fragment_events.csv တွင် မူရင်း frame numbers နှင့် ကြည့်နိုင်သည်။ Unique လူအရေအတွက်မဟုတ်ဘဲ fragment events ဖြစ်သည်။',
        '', 'ဆက်ဖြေရှင်းရန် လုပ်ငန်းစဉ်',
        '1. Detector input ကိုတူအောင် lock လုပ်ထားပါ။ Detector ပြောင်းသည့်အကျိုးနှင့် matching ပြောင်းသည့်အကျိုး မရောပါနှင့်။',
        '2. IDSW အတွက် active/lost competition၊ active-to-active crossing၊ first-export replacement၊ expired re-entry ကို သီးခြားစစ်ပါ။',
        '3. FN အသားတင်တိုးလာမှုကို ပြန်စစ်ရာတွင် တူညီ GT observation ပေါ် ယခင် TP → ယခု FN ဖြစ်သည့် actual frames ကို ရွေးပြီး active track ကို လွန်စွာဦးစားပေးမိသလား စစ်ရမည်။ Net FN +86 ကို newly missed event 86 ခုသာရှိသည်ဟု မယူဆရပါ။',
        '4. Frag အတွက် GT 9/10/17/38 ၏ gap များကို ဦးစားပေးစစ်ပါ။ Matching ကိုမသေချာသော်လည်း ချိတ်လိုက်ခြင်းနှင့် ရပ်ထားခြင်းတို့မှာ IDSW/FN အကျိုးအပြစ်ရှိသည်။',
        '5. နောက်ပြင်ဆင်ချက်တစ်ခုကိုသာ စမ်းပြီး သီးခြားမစမ်းရသေးသော data ပေါ် စစ်ပါ။ Same development set ပေါ် metric ကောင်းအောင် အမြဲပြန်ညှိခြင်းကို အတည်ပြုချက်အဖြစ် မသုံးပါနှင့်။',
        '', 'လက်ရှိနည်းနှစ်ခုကို ဘယ်လိုဖတ်မလဲ?',
        'Confirmed-first+score: စမ်းထားသော pair ထဲတွင် IDF1/HOTA နှင့် FN ပိုကောင်းသည်။',
        'Active-first: IDSW နှင့် fragmentation ပိုနည်းသော်လည်း FN တိုးသည်။ Identity continuity ကိုဦးစားပေးသော research candidate အဖြစ် validation လုပ်နိုင်သည်။',
        'Low-gap recovery ကို အားလုံးအတွက် ထပ်ဖြေလျှော့ခြင်း သို့မဟုတ် GT ကိုသုံးပြီး မှန်သော ID ရွေးပေးခြင်း မလုပ်ထားပါ။',
        'အထောက်အထားသည် inspected MOT17 half-val ပေါ်မှ exploratory result ဖြစ်သည်။ MOT20/live deployment/generalization ကို မသက်သေပြပါ။']
    (OUT/'remaining_report_burmese.txt').write_text('\n'.join(text)+'\n')
    with (OUT/'remaining_fix_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(old));w.writeheader();w.writerow(old);w.writerow(new)
    fonts=[]
    for i,w in ((6,'400'),(1,'700')):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=i);buf=io.BytesIO();font.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{w};}}')
    table='<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in ['Method','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑'])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in metrics)+'</tbody></table>'
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ကျန်သော ID ပြဿနာ ဖြေရှင်းခြင်း</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;line-height:2;background:#eef3f5;color:#173743;margin:0}main{max-width:1130px;margin:28px auto;padding:32px;background:white;border-radius:18px}h1{color:#176978}.note{padding:20px;background:#e7f4ef;border-left:5px solid #137d89;margin:20px 0}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:12px 8px;text-align:right;border-bottom:1px solid #d6e3e8}th{background:#205e6b;color:white}th:first-child,td:first-child{text-align:left}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}@media(max-width:650px){main{margin:0;padding:16px}h1{font-size:24px}}
</style><main><h1>ကျန်သော IDSW / fragmentation ကို ဖြေရှင်းရန်</h1><div class="note">စစ်တွေ့သော active/lost competition ကို ကိုင်တွယ်ရန် high matching ကို active → lost → tentative အစဉ်ပြောင်းစမ်းထားပါတယ်။ IDSW 13 ခုနှင့် Frag 21 ခုလျော့ပေမယ့် FN အသားတင် 86 ခုတိုးပါတယ်။ ဒီနည်းက tradeoff ရှိသော candidate ဖြစ်ပါတယ်။</div><div class="scroll">'''+table+'</div><pre>'+html.escape('\n'.join(text))+'</pre></main></html>'
    (OUT/'remaining_report_burmese.html').write_text(doc)
    print('Validated 243 switch patterns, +6 scene02 fragment changes, and the active-first comparison.')

if __name__=='__main__':main()

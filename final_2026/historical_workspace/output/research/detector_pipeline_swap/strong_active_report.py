"""Report the fixed .50 strong-active trial and paired missed-observation audit."""
import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
from fontTools.ttLib import TTFont

OUT=Path(__file__).resolve().parent/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))
def main():
    sources=[('Confirmed priority + score','priority_metrics.csv','confirmed_first_score'),
        ('Active-first အားလုံး','active_first_metrics.csv','active_first_score'),
        ('Strong-IoU active priority .50','strong_active_metrics.csv','strong_active_score')]
    rows=[next(r for r in read(file) if r['variant']==variant and r['sequence']=='COMBINED_SEQ') for _,file,variant in sources]
    with (OUT/'strong_active_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:assert abs(float(r['IDF1'])-200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFN'])+int(r['IDFP'])))<1e-9
    changes=read('strong_active_FN_changes.csv');reasons=read('strong_active_FN_reason_counts.csv')
    gained=sum(int(r['recovered_GT_observations']) for r in changes);lost=sum(int(r['newly_missed_GT_observations']) for r in changes)
    assert (gained,lost,lost-gained)==(260,366,106)
    assert sum(int(r['count']) for r in reasons)==366
    geom=read('strong_active_geometry_reference.csv')
    geom_totals={m:sum(int(r['geometry_only_min_FN']) for r in geom if r['method']==m) for m in ('confirmed_first_score','strong_active_score')}
    assert geom_totals==dict(confirmed_first_score=8793,strong_active_score=8838)
    plan=json.loads((OUT/'strong_active_plan.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in plan['sources'].items())
    text=['Strong-IoU active priority စမ်းသပ်မှု',
        'MOT17 half-validation scene 7 ခု၊ 2,652 frames။ Archived MOT detector input၊ GT၊ score thresholds၊ Kalman Q/R တူညီသည်။ ယခင်ကြည့်ပြီးသား development data ဖြစ်သည်။',
        'Hypothesis: IoU .50 ပြည့်သော active confirmed high matches ကိုသာ ဦးစားပေးလျှင် ID တည်ငြိမ်မှုကို ကူညီပြီး unconditional active-first ၏ FN တိုးမှုကို လျှော့နိုင်မလား?',
        'Rule: high score >=.60 နှင့် predicted IoU >=.50 ရှိသော active confirmed pairs ကိုအရင်ယူ။ ကျန် active/lost confirmed tracks ကို မူလ IoU .30 နှင့် joint matching လုပ်။ နောက်ဆုံး tentative tracks ကိုကျန် high boxes နှင့်ချိတ်။',
        'Low stage၊ births၊ confirmation နှင့် retention မပြောင်း။ GT ကို tracker ထဲ မသုံး။ .50 ကို မူလ low-stage threshold မှယူပြီး ဒီတစ်ခုတည်းကို စမ်းသည်။ Parameter grid မရှာပါ။',
        'Method | FP | FN | IDSW | Frag | IDF1 | HOTA']
    values=[]
    for (label,_,_),r in zip(sources,rows):
        line=[label,*[f'{int(r[k]):,}' for k in ('FP','FN','IDSW','Frag')],f"{float(r['IDF1']):.4f}",f"{float(r['HOTA']):.4f}"]
        values.append(line);text.append(' | '.join(line))
    text+=['', 'ရလဒ်အကဲဖြတ်ချက်',
        'ယခင် confirmed-priority+score နှင့်နှိုင်းလျှင် IDSW 243 → 220၊ Frag 538 → 511 လျော့ပြီး IDF1 78.6706 → 78.8295 တိုးသည်။',
        'ဒါပေမယ့် FP 3014 → 3049၊ FN 8883 → 8989 တိုးပြီး HOTA 67.5269 → 67.1585 ကျသည်။',
        'Unconditional active-first နှင့်နှိုင်းလျှင်လည်း FN က 8969 → 8989 တိုးသည်။ ထို့ကြောင့် FN tradeoff ကိုလျှော့နိုင်မည်ဆိုသည့် hypothesis မပြည့်ပါ။ ဒီနည်းကို metric အားလုံးပိုကောင်းသော solution အဖြစ် မရွေးပါ။',
        '', 'FN အသားတင် 106 တိုးခြင်းကို ခွဲစစ်ရာတွင်',
        'ယခင် missed → ယခု matched: 260 GT/frame observations',
        'ယခင် matched → ယခု missed: 366 GT/frame observations',
        '366 - 260 = net FN +106 ဖြစ်သည်။ Unique လူအရေအတွက် မဟုတ်ပါ။',
        'Newly missed 366 ခုထဲမှ 330 ခုတွင် ယခင် TP box ၏ geometry နှင့် score တူသော box ကို နည်းသစ်က export လုပ်ထားသေးသည်။ သို့သော် CLEAR က မူလ GT နှင့် မချိတ်တော့ပါ။ Detector က box ပျောက်သွားကြောင်း မဆိုလိုပါ။',
        'အခြား observed labels: low box အတွက် prior track က အခြားboxနှင့်ချိတ် 13၊ prior track lost ဖြစ်ပြီး low stage မပါဝင် 12၊ high box confirmation စောင့် 8၊ prior CLEAR GT track မရှိ 2၊ prior active track မရွေးခံရ 1။',
        'ဒီ labels များက offline outcome descriptions ဖြစ်ပြီး unique physical causal attribution မဟုတ်ပါ။',
        '', 'Geometry-only reference (official metric မဟုတ်)',
        'တူညီသော evaluated GT နှင့် exported boxes ကို frame တစ်ခုချင်း identity မစဉ်းစားဘဲ maximum-cardinality IoU .5 matching လုပ်ထားသည်။',
        'ယခင် refined: geometry-only minimum FN 8793; actual CLEAR FN 8883။',
        'Strong-active: geometry-only minimum FN 8838; actual CLEAR FN 8989။',
        'Geometry reference FN +45 နှင့် CLEAR/reference gap +61 ပေါင်းလျှင် actual FN +106 ဖြစ်သည်။ ဒါက aggregate algebraic decomposition ဖြစ်ပြီး unique causal blame မဟုတ်ပါ။',
        'ဤ reference သည် GT-assisted optimistic diagnostic သာဖြစ်သည်။ CLEAR/HOTA/IDF1 ကို အစားမထိုးသလို tracking ဆုံးဖြတ်ချက်အတွက်လည်း မသုံးပါ။',
        '', 'နောက်ဦးစားပေးကြည့်ရန် trajectories',
        'MOT17-04 GT96: newly missed 115 observations',
        'MOT17-04 GT93: 64; GT132: 48',
        'MOT17-02 GT27: 57',
        'ဒီ 4 trajectories ပေါ်တွင် 284/366 newly missed observations ရှိသည်။ original frame numbers ကို strong_active_newly_missed.csv မှကြည့်နိုင်သည်။',
        '', 'လက်ရှိဆုံးဖြတ်ချက်',
        'Confirmed-priority+score ကို FN/HOTA comparison baseline အဖြစ် ထိန်းထားပါ။ Strong-active ကို IDSW/Frag အတွက် exploratory ablation အဖြစ် သီးခြားထားပါ။',
        'Threshold အသစ်ထပ်ရှာမည့်အစား အထက်ပါ GT trajectories တွင် same exported box က ဘယ် GT/ID နှင့် ပြောင်းချိတ်သလဲ စစ်ခြင်းကို ဦးစားပေးပါ။',
        'ယခင် inspected development windows များပေါ်မှရလဒ်ဖြစ်၍ new data/MOT20/live video validation မပြီးသေးပါ။']
    content='\n'.join(text)+'\n';(OUT/'strong_active_report_burmese.txt').write_text(content)
    fonts=[]
    for i,w in ((6,'400'),(1,'700')):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=i);buf=io.BytesIO();font.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{w};}}')
    table='<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in ['Method','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑'])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in line)+'</tr>' for line in values)+'</tbody></table>'
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Strong active priority စမ်းသပ်မှု</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;line-height:2;background:#eef3f5;color:#173743;margin:0}main{max-width:1160px;margin:28px auto;padding:32px;background:white;border-radius:18px}h1{color:#176978}.note{padding:20px;background:#e7f4ef;border-left:5px solid #137d89;margin:20px 0}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:12px 8px;text-align:right;border-bottom:1px solid #d6e3e8}th{background:#205e6b;color:white}th:first-child,td:first-child{text-align:left}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}@media(max-width:650px){main{margin:0;padding:16px}h1{font-size:24px}}
</style><main><h1>Strong-IoU active priority စမ်းသပ်မှု</h1><div class="note">IDSW/Frag လျော့ပြီး IDF1 တိုးပေမယ့် FN တိုးကာ HOTA ကျပါတယ်။ FN tradeoff ကိုလျှော့ရန်ဆိုသည့် hypothesis မပြည့်ပါ။ Newly missed observations 366 ခုထဲမှ 330 ခုမှာ box ကိုထုတ်ပေးထားသေးပြီး CLEAR assignment ကွာခြားနေခြင်းဖြစ်ပါတယ်။</div><div class="scroll">'''+table+'</div><pre>'+html.escape(content)+'</pre></main></html>'
    (OUT/'strong_active_report_burmese.html').write_text(doc)
    checks=json.loads((OUT/'strong_active_checks.json').read_text());checks.update(all_source_hashes_unchanged=True,paired_gain_loss_net_FN_verified=True,geometry_reference_decomposition_verified=True)
    (OUT/'strong_active_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Report validated: three methods, paired TP changes and geometry-only diagnostic reference.')

if __name__=='__main__':main()

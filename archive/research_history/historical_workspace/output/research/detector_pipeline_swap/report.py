"""Evidence-based solution direction: negative pilots, detector swap, core matching."""
import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
ORDER=['zoo_s_pipeline','mot_ablation_pipeline','confirmed_first','confirmed_first_score','official_reference']
NAMES={
 'zoo_s_pipeline':'မူလ detector + ကိုယ်ပိုင် tracker',
 'mot_ablation_pipeline':'MOT detector pipeline + tracker အတူတူ',
 'confirmed_first':'MOT pipeline + confirmed tracks ဦးစားပေး',
 'confirmed_first_score':'MOT pipeline + priority + score fusion',
 'official_reference':'Archived official ByteTrack reference',
}

def read(p):return list(csv.DictReader(p.open()))
def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def main():
    rows=read(OUT/'metrics.csv')+read(OUT/'priority_metrics.csv')+read(OUT/'reference_metrics.csv')
    assert len(rows)==40
    combined={r['variant']:r for r in rows if r['sequence']=='COMBINED_SEQ'}
    assert set(combined)==set(ORDER)
    for name,r in combined.items():
        for k in ('FP','FN','IDSW','Frag','IDTP','IDFN','IDFP'):
            assert int(r[k])==sum(int(s[k]) for s in rows if s['variant']==name and s['sequence']!='COMBINED_SEQ')
        assert abs(float(r['IDF1'])-200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFN'])+int(r['IDFP'])))<1e-9
    write('all_comparison_metrics.csv',rows)
    write('combined_comparison.csv',[combined[n] for n in ORDER])
    deltas=[]
    for left,right in [('zoo_s_pipeline','mot_ablation_pipeline'),('mot_ablation_pipeline','confirmed_first'),('confirmed_first','confirmed_first_score'),('mot_ablation_pipeline','confirmed_first_score')]:
        deltas.append(dict(before=left,after=right,**{f'delta_{k}':float(combined[right][k])-float(combined[left][k]) for k in ('FP','FN','IDSW','Frag','IDF1','HOTA')}))
    write('controlled_deltas.csv',deltas)
    per_scene=[]
    for scene in sorted({r['sequence'] for r in rows if r['sequence']!='COMBINED_SEQ'}):
        group={r['variant']:r for r in rows if r['sequence']==scene}
        per_scene.append(dict(sequence=scene,
            detector_pipeline_delta_IDF1=float(group['mot_ablation_pipeline']['IDF1'])-float(group['zoo_s_pipeline']['IDF1']),
            detector_pipeline_delta_HOTA=float(group['mot_ablation_pipeline']['HOTA'])-float(group['zoo_s_pipeline']['HOTA']),
            matching_refinement_delta_IDF1=float(group['confirmed_first_score']['IDF1'])-float(group['mot_ablation_pipeline']['IDF1']),
            matching_refinement_delta_HOTA=float(group['confirmed_first_score']['HOTA'])-float(group['mot_ablation_pipeline']['HOTA']),
            matching_refinement_delta_IDSW=int(group['confirmed_first_score']['IDSW'])-int(group['mot_ablation_pipeline']['IDSW']),
            matching_refinement_delta_Frag=int(group['confirmed_first_score']['Frag'])-int(group['mot_ablation_pipeline']['Frag'])))
    write('per_scene_deltas.csv',per_scene)
    tile=read(ROOT/'tiled_detection_pilot/results/combined_metrics.csv')+read(ROOT/'tiled_detection_pilot/conservative_results/combined_metrics.csv')
    write('detector_only_pilot_comparison.csv',tile)
    metric_table=[]
    for name in ORDER:
        r=combined[name];metric_table.append([NAMES[name],*[f"{int(r[k]):,}" for k in ('FP','FN','IDSW','Frag')],f"{float(r['IDF1']):.3f}",f"{float(r['HOTA']):.3f}"])
    text=['ဖြေရှင်းရန် အထောက်အထားရှိသော လမ်းကြောင်း — Detector pipeline + ကိုယ်ပိုင် tracker',
        'အဓိကတွေ့ရှိချက်: Detector input ပိုသင့်တော်လာသောအခါ tracker ကိုမပြောင်းဘဲ IDF1/HOTA အများကြီးတိုးသည်။ ထို input တူညီအပေါ် confirmed-track priority နှင့် confidence score fusion က FP/FN/IDSW ကို ထပ်လျှော့နိုင်သော်လည်း fragmentation မလျော့သေးပါ။',
        'ဤ report သည် ပြဿနာအားလုံး ဖြေရှင်းပြီးကြောင်း မဆိုပါ။ MOT17 half-validation ပေါ်မှ exploratory result ဖြစ်သည်။',
        'A. စမ်းပြီး မရွေးထားသော လမ်းကြောင်း: Tiled detection pilot',
        'Scene 11 ခုမှ ကြိုသတ်မှတ်ထားသော frame 3 ခုစီ၊ စုစုပေါင်း 33 frames ကို စမ်းသည်။ Tracker metrics မတွက်ပါ။',
        'မူလ frame + overlapping crops 4 ခုကို YOLOX-S model တူညီဖြင့်စစ်၍ NMS ဖြင့်ပေါင်းသည်။ Detector forward passes က 1 မှ 5 ဖြစ်လာသည်။',
        'Naive tiling တွင် recall တိုးသော်လည်း FP အများကြီးတိုးသည်။ Full-frame boxes ကိုထိန်းပြီး tile additions များကို .60 confidence နှင့် IoS .80 duplicate filter ဖြင့် စစ်သည့် exploratory amendment က gain နည်းသည်။',
        'ဤ prototype ကို လက်ရှိ FP ထိန်းချုပ်ရေးအတွက် အတည်ပြုထားသော ဖြေရှင်းချက်အဖြစ် မရွေးပါ။ SAHI paper ၏ numerical reproduction မဟုတ်ပါ။','']
    for r in tile:text.append(f"{r['benchmark']} / {r['method']}: TP {r['TP']}, FP {r['FP']}, FN {r['FN']}, recall {float(r['detection_recall_pct']):.2f}%, precision {float(r['detection_precision_pct']):.2f}%")
    text+=['','B. ပိုကောင်းသော detector pipeline ကို ကိုယ်ပိုင် tracker အတူတူဖြင့်စမ်းခြင်း',
        'MOT17 scene 7 ခု၏ တူညီသော half-validation frames 2,652 ခုကိုသာ နှိုင်းယှဉ်သည်။ မူလ full-scene scores နှင့် မရောရပါ။',
        'မူလ pipeline: OpenCV Zoo YOLOX-S / 640 input / NMS .50။',
        'အခြား pipeline: အရင် GPU run မှ archived YOLOX-X ablation detections / 800x1440 input / NMS .70 / FP16။ Checkpoint hash နှင့် split metadata ကိုစစ်ထားသည်။',
        'Archived checkpoint filename/hash နှင့် official model-zoo provenance က MOT17-half-train + CrowdHuman ablation model ဟု ဖော်ပြသည်။ GPU inference ကို ဒီစမ်းသပ်မှုမှာ ပြန်မလုပ်ပါ။',
        'ဒီနှိုင်းယှဉ်မှုက detector pipeline တစ်ခုလုံးပြောင်းခြင်းဖြစ်သည်။ Architecture၊ training/domain၊ input resolution၊ NMS နှင့် precision တို့ ကွာသဖြင့် training သို့မဟုတ် resolution တစ်ခုတည်းကြောင့်ဟု မသတ်မှတ်နိုင်ပါ။',
        'Tracker: မူလ ကိုယ်ပိုင် OpenCV Kalman / IoU / Hungarian / lifecycle code အတူတူ။ Low .10 / high .60 / IoU .30,.50 / retention 1 second အတူတူ။ Extra recovery၊ appearance နှင့် low-score births မပါပါ။',
        'မူလ source GT ကို frame window အလိုက် reindex လုပ်ပြီး နှစ်နည်းလုံးသုံးသည်။ Archive GT geometry/ID/mark/class အတိအကျတူပြီး visibility-only rounding <=5.01e-9 ရှိခြင်းကို သီးခြားမှတ်တမ်းတင်သည်။',
        'Method | FP | FN | IDSW | Frag | IDF1 | HOTA',*[' | '.join(r) for r in metric_table],
        '', 'C. Detector input တူညီအပေါ် ကိုယ်ပိုင် matching code ပြင်စမ်းခြင်း',
        'Confirmed-first: အတည်ပြုပြီးသား confirmed tracks က high-score boxes ကို အရင် matching လုပ်ပြီး tentative tracks က ကျန် boxes ကိုယူသည်။',
        'Score fusion: confirmed-first နှင့်နှိုင်းလျှင် high stage ၏ secondary reward ကို IoU မှ IoU × detection score သို့ ပြောင်းသည်။ Eligible pair count ကို ဦးစားပေးမှုနှင့် hard thresholds မပြောင်းပါ။ Low stage မပြောင်းပါ။',
        'Priority/Fusion မပါသော code path သည် မူလ tracker outputs နှင့် frame တိုင်းအတိအကျတူကြောင်း စစ်ထားသည်။ GT ကို tracker ထဲ မပေးပါ။',
        'MOT detector + မူလကိုယ်ပိုင် tracker နှင့် priority+score ကိုနှိုင်းလျှင်:',
        'FP: 3,065 → 3,014 (51 လျော့)',
        'FN: 8,906 → 8,883 (23 လျော့)',
        'IDSW: 260 → 243 (17 လျော့)',
        'Frag: 533 → 538 (5 တိုး)',
        'IDF1: 77.984 → 78.671; HOTA: 67.014 → 67.527',
        'အမှား 3 မျိုးနှင့် score နှစ်ခု တိုးတက်သော်လည်း Frag တိုးနေသေးသည်။ Statistical significance သို့မဟုတ် scene အားလုံးတိုးတက်ကြောင်း မဆိုပါ။',
        '', 'D. လက်ရှိအကြံပြုချက်',
        '1. Threshold decimal ကို ထပ်ရှာခြင်းထက် person/MOT အတွက် သင့်တော်သော pretrained detector pipeline ကို သုံးပြီး အသုံးဝင်သော box coverage တိုးစေပါ။',
        '2. ကိုယ်ပိုင် tracker တွင် confirmed-track priority နှင့် high-stage score fusion ကို သီးခြားအပိုင်းအဖြစ် ဖတ်ရှုနိုင်အောင်ထားပါ။',
        '3. Remaining ID switches/fragmentation အတွက် တူညီသော detector input ပေါ် trajectory failures ကိုစစ်ပါ။ Recovery gap ကို အလိုအလျောက် မတိုးပါနှင့်။',
        '4. MOT20၊ မစမ်းရသေးသော data နှင့် live deployment ကို ထပ်စစ်ရမည်။ လက်ရှိ Mac live demo က မူလ YOLOX-S model ကိုသာသုံးနေသေးသည်။ Stronger-model checkpoint/export ကို deployment အတွက် သီးခြားပြင်ဆင်ရမည်။',
        '', 'ကန့်သတ်ချက်များ',
        'Archived official tracker သည် evaluation reference သာဖြစ်သည်။ ကိုယ်ပိုင် tracker ရလဒ်အဖြစ် မဖော်ပြပါ။ Official pipeline ၏ motion state၊ settings၊ lifecycle နှင့် output filters ကွာသည်။',
        'မူလ detector က လူများစွာလွတ်နေသောကြောင့် raw IDSW နည်းခြင်းကို identity ပိုကောင်းသည်ဟု မဆိုနိုင်ပါ။ တူညီ detector input ပေါ် 260 → 243 ကိုသာ matching refinement အတွက် အဓိကနှိုင်းပါ။',
        'Data ကို ယခင်က ကြည့်ပြီးသားဖြစ်သည်။ Exploratory sequential ablations ဖြစ်ပြီး independent validation မဟုတ်ပါ။ Model သို့မဟုတ် algorithm အသစ်တီထွင်သည်ဟု မကြေညာပါ။ Code တည်ဆောက်မှုမှာ AI အကူအညီ ပါဝင်သည်။',
        'Primary sources: https://github.com/ifzhang/ByteTrack#model-zoo ; https://github.com/ifzhang/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/yolox/tracker/matching.py ; https://arxiv.org/abs/2202.06934']
    (OUT/'report_burmese.txt').write_text('\n'.join(text)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    labels=['Old + own','MOT + own','+ Priority','+ Score','Official ref.']
    colors=['#8b9aa6','#238993','#3f9f8b','#b55070','#6c6ca6']
    for ax,key in zip(axes.ravel(),('IDF1','HOTA','FN','FP','IDSW','Frag')):
        values=[float(combined[n][key]) for n in ORDER]
        ax.bar(range(5),values,color=colors);ax.set_xticks(range(5),labels,rotation=25)
        ax.set_title(key+(' (higher is better)' if key in ('IDF1','HOTA') else ' (lower is better)'))
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.margins(y=.2)
        for i,y in enumerate(values):ax.text(i,y,f'{y:.2f}' if key in ('IDF1','HOTA') else f'{int(y):,}',ha='center',va='bottom',fontsize=8)
    fig.suptitle('Same MOT17 half-val windows: 2,652 frames | Audited tracking evaluation\nDetector pipeline swap first; matching refinements on identical MOT detections',fontsize=13)
    fig.savefig(OUT/'pipeline_and_matching_comparison.png',dpi=180);plt.close(fig)
    fonts=[]
    for index,weight in ((6,'400'),(1,'700')):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=index);buf=io.BytesIO();font.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{weight};}}')
    image=base64.b64encode((OUT/'pipeline_and_matching_comparison.png').read_bytes()).decode()
    scene_table=[[r['sequence'],f"{r['detector_pipeline_delta_HOTA']:+.3f}",f"{r['matching_refinement_delta_HOTA']:+.3f}",f"{r['matching_refinement_delta_IDSW']:+d}",f"{r['matching_refinement_delta_Frag']:+d}"] for r in per_scene]
    tiles=[[r['benchmark'],r['method'],r['TP'],r['FP'],f"{float(r['detection_recall_pct']):.2f}%",f"{float(r['detection_precision_pct']):.2f}%"] for r in tile]
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ဖြေရှင်းရန် အထောက်အထားရှိသောလမ်းကြောင်း</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;line-height:2;background:#eef3f5;color:#173743;margin:0}main{max-width:1190px;margin:26px auto;padding:32px;background:white;border-radius:18px}h1,h2{color:#176978}.note{padding:20px;background:#e6f4ee;border-left:5px solid #137d89;margin:20px 0}.warning{background:#fff3df;border-color:#d49b3b}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:12px 9px;border-bottom:1px solid #d5e3e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#205e6b;color:white}tr:nth-child(even){background:#f4f8fa}img{max-width:100%;height:auto;margin:20px 0}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}a{color:#167b8b}@media(max-width:650px){main{padding:15px;margin:0}h1{font-size:24px}}
</style><main><h1>ဖြေရှင်းရန် အထောက်အထားရှိသော လမ်းကြောင်း</h1><div class="note"><b>တွေ့ရှိချက်:</b> ဒီတူညီသော half-validation comparison အတွင်း detector pipeline ပြောင်းခြင်းက ကြီးမားသောတိုးတက်မှု ရစေပါတယ်။ တူညီ detector input ပေါ် confirmed priority + score fusion က FP/FN/IDSW ကို ထပ်လျှော့ပေးပေမယ့် fragmentation 5 ခု တိုးနေသေးပါတယ်။</div><div class="note warning"><b>Scope:</b> ဒီ tracking comparison က MOT17 half-validation frames 2,652 ခုအတွက်သာ ဖြစ်ပါတယ်။ Archived GPU detections ကို ပြန်သုံးထားပြီး MOT20/live deployment ကို ဒီအဆင့်မှာ မစမ်းထားပါ။</div><h2>တူညီသော frame windows မှာ tracking နှိုင်းယှဉ်ချက်</h2>'''+table(['Method','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑'],metric_table)+f'<img alt="Detector pipeline and matching results" src="data:image/png;base64,{image}"><h2>Scene တစ်ခုချင်းစီ ပြောင်းလဲမှု</h2>'+table(['Scene','Detector swap ΔHOTA','Matching refinement ΔHOTA','Refinement ΔIDSW','Refinement ΔFrag'],scene_table)+'<h2>အစောပိုင်း detector-only tiling pilot — 33 frames</h2>'+table(['Dataset','Method','TP','FP','Recall','Precision'],tiles)+'<p>Tiling idea ကို <a href="https://arxiv.org/abs/2202.06934">SAHI paper</a> မှ လေ့လာနိုင်ပါတယ်။ ဒီ prototype က အဲဒီနည်း၏ numerical reproduction မဟုတ်ပါ။ Pretrained ablation model provenance ကို <a href="https://github.com/ifzhang/ByteTrack#model-zoo">official ByteTrack model zoo</a> မှ စစ်ထားပါတယ်။ Score fusion ၏ မူရင်း implementation ကို <a href="https://github.com/ifzhang/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/yolox/tracker/matching.py">official matching code</a> မှ လေ့လာနိုင်ပါတယ်။</p><h2>အဆင့်လိုက်ရှင်းလင်းချက်နှင့် ကန့်သတ်ချက်များ</h2><pre>'+html.escape('\n'.join(text))+'</pre></main></html>'
    (OUT/'report_burmese.html').write_text(doc)
    print('Saved report and 5-method comparison. Detector-pipeline and tracker effects are separated.')

if __name__=='__main__':main()

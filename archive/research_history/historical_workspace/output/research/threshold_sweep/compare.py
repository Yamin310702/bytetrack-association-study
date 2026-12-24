"""Validate and summarize the completed five-floor sweep; no metric recomputation."""
import csv
import json
import base64
import io
import html
from pathlib import Path
from fontTools.ttLib import TTFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
FLOORS = [.10, .12, .125, .13, .15]

def write(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def main():
    rows = list(csv.DictReader((OUT/'metrics.csv').open()))
    assert len(rows)==65
    for r in rows:
        for k in r:
            if k not in ('benchmark', 'sequence', 'variant'):
                r[k] = float(r[k])
    combined = [r for r in rows if r['sequence']=='COMBINED_SEQ']
    deltas, wins = [], []
    report = ['LOW-SCORE THRESHOLD စမ်းသပ်မှု — တန်ဖိုး ၅ ခု နှိုင်းယှဉ်ချက်',
        'စမ်းထားသော threshold: 0.10, 0.12, 0.125, 0.13, 0.15',
        'MOT17 scene ၇ ခုနှင့် MOT20 scene ၄ ခု၊ frame အားလုံးကို replay လုပ်ထားသည်။',
        'Threshold တစ်ခုတည်းကို ပြောင်းထားသည်။ Detector cache၊ Kalman၊ IoU နှင့် track lifecycle မပြောင်းထားပါ။',
        'Extra motion gate၊ appearance၊ low-score birth၊ extra gap recovery မထည့်ထားပါ။',
        '0.10 / 0.15 exports များသည် မူလ professor-aligned outputs များနှင့် အတိအကျတူကြောင်း စစ်ထားသည်။ ထို endpoints ၏ audited metrics ကို ပြန်သုံးထားသည်။',
        'အလယ် threshold ၃ ခုကို audited evaluator ဖြင့် အသစ်တွက်ထားသည်။',
        'ဒီ dataset များကို ယခင်ကကြည့်ပြီးသားဖြစ်သောကြောင့် development comparison ဖြစ်သည်။ Independent validation မဟုတ်ပါ။', '']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(2, 3, figsize=(14,8), constrained_layout=True)
    colors = ['#137c8b', '#b24b68']
    for bi, benchmark in enumerate(('MOT17','MOT20')):
        group = sorted([r for r in combined if r['benchmark']==benchmark], key=lambda r:r['threshold'])
        assert [r['threshold'] for r in group]==FLOORS
        base = group[0]
        scene_names = sorted({r['sequence'] for r in rows if r['benchmark']==benchmark and r['sequence']!='COMBINED_SEQ'})
        for r in group:
            for key in ('FP','FN','IDSW','Frag','IDTP','IDFN','IDFP','low_visibility_gt','low_visibility_matched'):
                assert sum(s[key] for s in rows if s['benchmark']==benchmark and s['variant']==r['variant'] and s['sequence']!='COMBINED_SEQ')==r[key]
            deltas.append(dict(benchmark=benchmark, threshold=r['threshold'],
                **{f'delta_{k}_vs_010':r[k]-base[k] for k in ('FP','FN','IDSW','Frag','IDF1','HOTA','low_visibility_recall_pct')}))
        report += [benchmark, 'threshold | FP | FN | IDSW | Frag | IDF1 | HOTA | low-visibility recall %']
        for r in group:
            report.append(f"{r['threshold']:g} | {int(r['FP'])} | {int(r['FN'])} | {int(r['IDSW'])} | {int(r['Frag'])} | {r['IDF1']:.4f} | {r['HOTA']:.4f} | {r['low_visibility_recall_pct']:.4f}")
        for metric, direction in (('IDF1',max),('HOTA',max),('FP',min),('FN',min),('IDSW',min),('Frag',min)):
            best = direction(r[metric] for r in group)
            winners = [f"{r['threshold']:g}" for r in group if abs(r[metric]-best)<1e-10]
            wins.append(dict(benchmark=benchmark, metric=metric, best_value=best, thresholds=' / '.join(winners)))
            report.append(f"{metric} အကောင်းဆုံး: threshold {' / '.join(winners)} (value {best:.4f})")
        for r in group[1:]:
            scene_delta = []
            for scene in scene_names:
                a = next(s for s in rows if s['benchmark']==benchmark and s['sequence']==scene and s['threshold']==.10)
                b = next(s for s in rows if s['benchmark']==benchmark and s['sequence']==scene and s['threshold']==r['threshold'])
                scene_delta.append(b['HOTA']-a['HOTA'])
            report.append(f"Threshold {r['threshold']:g}: HOTA vs 0.10 — ပိုကောင်းသော scene {sum(d>1e-10 for d in scene_delta)}, ပိုဆိုးသော scene {sum(d< -1e-10 for d in scene_delta)}, တူညီ {sum(abs(d)<=1e-10 for d in scene_delta)}")
        report.append('')
        for j, metric in enumerate(('IDF1','HOTA','FP')):
            ax = axes[bi,j]
            values=[r[metric] for r in group]
            ax.plot(range(5),values,'o-',color=colors[bi],linewidth=2)
            ax.set_xticks(range(5),[f'{v:g}' for v in FLOORS])
            ax.set_xlabel('Minimum low-score confidence')
            ax.set_title(f'{benchmark} | {metric} '+('(higher is better)' if metric!='FP' else '(lower is better)'))
            ax.grid(axis='y',alpha=.2)
            ax.margins(y=.22)
            for x,y in enumerate(values):
                ax.annotate(f'{y:.3f}' if metric!='FP' else str(int(y)),(x,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    fig.suptitle('Five fixed low-score thresholds | Same detections and tracker settings\nDevelopment comparison; audited IDF1; no extra motion gate', fontsize=15)
    fig.savefig(OUT/'five_threshold_comparison.png', dpi=180)
    plt.close(fig)
    write('deltas_vs_010.csv', deltas)
    write('best_by_metric.csv',wins)
    ordered=sorted(combined,key=lambda r:(r['benchmark'],r['threshold']))
    write('comparison_five_thresholds.csv',ordered)
    report += ['ဖတ်ရှုရန်',
        'FP = မှားယွင်းသော tracking outputs; FN = မချိတ်နိုင်သော ground-truth observations။',
        'IDSW = ID ပြောင်းခြင်း; Frag = tracking ပြတ်တောက်ခြင်း။ လေးခုလုံး နည်းလေကောင်းလေ။',
        'IDF1 = identity မှန်ကန်မှုဆိုင်ရာ score; HOTA = detection နှင့် association နှစ်ခုလုံးဆိုင်ရာ score။ များလေကောင်းလေ။',
        'IDF1/HOTA ကွာခြားမှုကို percentage points အဖြစ်ဖော်ပြရမည်။',
        'Threshold တိုးလျှင် ရလဒ်အားလုံး အစဉ်လိုက်ကောင်းလာ/ဆိုးလာမည်ဟု မယူဆရပါ။ Track history နှင့် assignment များပါ ပြောင်းနိုင်သည်။',
        'ဒီရလဒ်က စမ်းထားသော settings နှင့် dataset များအတွက်သာ ဖြစ်သည်။ Threshold တစ်ခုကို အားလုံးအတွက်အကောင်းဆုံးဟု မသတ်မှတ်ရပါ။']
    (OUT/'report_burmese.txt').write_text('\n'.join(report)+'\n')
    fonts=[]
    for index, weight in ((6,'400'),(1,'700')):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=index)
        buf=io.BytesIO();font.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{weight};}}')
    sections=[]
    for benchmark in ('MOT17','MOT20'):
        group=[r for r in ordered if r['benchmark']==benchmark]
        best=max(group,key=lambda r:r['HOTA'])
        base=group[0]
        columns=['threshold','FP','FN','IDSW','Frag','IDF1','HOTA','low_visibility_recall_pct']
        labels=['Threshold','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑','Low-vis recall % ↑']
        body=[]
        for r in group:
            cells=[]
            for k in columns:
                if k=='threshold':v=f"{r[k]:g}"
                elif k in ('IDF1','HOTA','low_visibility_recall_pct'):v=f"{r[k]:.4f}"
                else:v=f"{int(r[k]):,}"
                cells.append('<td>'+v+'</td>')
            body.append(('<tr class="best">' if r is best else '<tr>')+''.join(cells)+'</tr>')
        sections.append(f'<section><h2>{benchmark}</h2><p>HOTA အမြင့်ဆုံး threshold: <b>{best["threshold"]:g}</b>။ ဒီရွေးချယ်မှုက စမ်းထားသော dataset နှင့် settings အတွက်သာ ဖြစ်ပါတယ်။</p>'
            +'<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in labels)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
            +f'<p>0.10 နှင့် နှိုင်းယှဉ်လျှင် HOTA {best["HOTA"]-base["HOTA"]:+.4f} points၊ IDF1 {best["IDF1"]-base["IDF1"]:+.4f} points ဖြစ်ပါတယ်။ FP / FN / IDSW / Frag ကိုလည်း အတူကြည့်ပြီး ရွေးပါ။</p></section>')
    chart=base64.b64encode((OUT/'five_threshold_comparison.png').read_bytes()).decode()
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Low-score threshold ၅ ခု နှိုင်းယှဉ်ချက်</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;margin:0;background:#eef3f5;color:#18343f;line-height:1.95}main{max-width:1120px;margin:32px auto;padding:30px;background:white;border-radius:18px}h1{font-size:29px;color:#176978}h2{color:#176978}section{margin:30px 0}.note{padding:20px;background:#e8f5f1;border-left:5px solid #137c8b}table{border-collapse:collapse;width:100%;font-family:Arial,Myanmar,sans-serif;font-size:14px}th,td{padding:13px 9px;text-align:right;border-bottom:1px solid #d5e2e7;white-space:nowrap}th{background:#215d6a;color:white}.best{background:#def2e9;font-weight:bold}.scroll{overflow-x:auto}img{width:100%;height:auto}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}p{margin:14px 0}@media(max-width:650px){main{margin:0;padding:18px}h1{font-size:23px}}
</style><main><h1>Low-score threshold ၅ ခု နှိုင်းယှဉ်ချက်</h1><div class="note">Threshold တစ်ခုပဲ ပြောင်းထားပါတယ်။ YOLOX-S detections၊ Kalman Filter၊ IoU matching နှင့် track lifecycle တူညီပါတယ်။ Motion gate ထပ်မထည့်ထားပါ။ စမ်းသပ်မှုအားလုံးက development data ပေါ်က ရလဒ်တွေ ဖြစ်ပါတယ်။</div>'''+''.join(sections)+f'<section><h2>ရလဒ်ပုံများ</h2><img alt="IDF1 HOTA FP across five thresholds" src="data:image/png;base64,{chart}"></section><section><h2>အသေးစိတ် မှတ်တမ်း</h2><pre>'+html.escape('\n'.join(report))+'</pre></section></main></html>'
    (OUT/'report_burmese.html').write_text(doc)
    checks=json.loads((OUT/'checks.json').read_text())
    checks.update(combined_count_sums_verified=True, five_floors_present_per_dataset=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('\n'.join(report))

if __name__=='__main__':main()

"""Summarize six confidence floors with explicit .08 versus .10 tradeoffs."""
import base64
import csv
import html
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
FLOORS=[.08,.10,.12,.125,.13,.15]
COUNTS=['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN','low_visibility_gt','low_visibility_matched']

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    rows=list(csv.DictReader((OUT/'metrics.csv').open()))
    assert len(rows)==78
    for r in rows:
        for k in r:
            if k not in ('benchmark','sequence','variant'):r[k]=float(r[k])
        for k in COUNTS:r[k]=int(r[k])
    combined=sorted([r for r in rows if r['sequence']=='COMBINED_SEQ'],key=lambda r:(r['benchmark'],r['threshold']))
    stages=list(csv.DictReader((OUT/'stage_counts.csv').open()))
    checks=json.loads((OUT/'checks.json').read_text())
    cache_rows=[]
    for path in sorted(OUT.glob('MOT*/cache/*.json')):
        record=json.loads(path.read_text())
        cache_rows.append(dict(benchmark=path.parents[1].name,sequence=path.stem,**record['comparison_to_original']))
    assert len(cache_rows)==11
    write('cache_comparison.csv',cache_rows)
    report=['LOW-SCORE THRESHOLD 0.08 စမ်းသပ်မှု — threshold ၆ ခု နှိုင်းယှဉ်ချက်',
        '0.08 / 0.10 / 0.12 / 0.125 / 0.13 / 0.15',
        'MOT17 scene ၇ ခု (5,316 frames) နှင့် MOT20 scene ၄ ခု (8,931 frames) အားလုံးကို စမ်းထားသည်။',
        'YOLOX-S detector မှ 0.08 အထိ box များ အသစ်ပြန်ထုတ်ပြီး threshold ၆ ခုလုံးက cache တစ်ခုတည်းကို သုံးသည်။',
        'Tracker ၏ low-score candidate floor ကို 0.08 ထိ လျှော့ထားသည်။ Matching threshold တစ်ခုတည်းကို ၆ မျိုးနှိုင်းယှဉ်ထားသည်။',
        'High-score threshold 0.60၊ high IoU 0.30၊ low IoU 0.50၊ Kalman Q/R နှင့် track lifecycle ကို တူညီစွာထားသည်။',
        'Appearance၊ extra motion gate၊ low-score births နှင့် extra gap recovery မထည့်ထားပါ။',
        'မူလ detector/tracker code နှင့် cache များကို မပြောင်းထားပါ။ သီးခြား experiment copy ကိုသာ အသုံးပြုသည်။',
        'Code တည်ဆောက်မှုမှာ AI အကူအညီပါဝင်သည်။ Pretrained detector ကို ပြန် train မလုပ်ထားပါ။',
        'ယခင်ကြည့်ပြီးသား training data ဖြစ်သဖြင့် development comparison ဖြစ်သည်။ Held-out validation မဟုတ်ပါ။',
        'IDF1 ကို ပြင်ဆင်စစ်ဆေးပြီးသား audited evaluator ဖြင့် တွက်သည်။ ယခင် legacy IDF1 နှင့် မရောရပါ။',
        'ယခင် threshold ၅ ခု၏ outputs အားလုံး မူလနှင့် အတိအကျတူသလား: '+str(checks['all_previous_five_exports_exact']),
        'အတိအကျတူလျှင်သာ ယခင် audited metrics ကို ပြန်သုံးသည်။ မတူလျှင် threshold ၆ ခုလုံးကို အသစ်တွက်သည်။','']
    differences=[];winners=[];sections=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,4,figsize=(17,8),constrained_layout=True)
    colors=['#117d89','#b04e70']
    for bi,benchmark in enumerate(('MOT17','MOT20')):
        group=[r for r in combined if r['benchmark']==benchmark]
        assert [r['threshold'] for r in group]==FLOORS
        base=next(r for r in group if r['threshold']==.10)
        new=group[0]
        for r in group:
            per=[s for s in rows if s['benchmark']==benchmark and s['variant']==r['variant'] and s['sequence']!='COMBINED_SEQ']
            assert len(per)==(7 if benchmark=='MOT17' else 4)
            for k in COUNTS:assert sum(s[k] for s in per)==r[k],(benchmark,k)
            differences.append(dict(benchmark=benchmark,threshold=r['threshold'],**{f'delta_{k}_vs_010':r[k]-base[k] for k in ('FP','FN','IDSW','Frag','IDF1','HOTA','low_visibility_matched')}))
        report.extend([benchmark,'threshold | FP | FN | IDSW | Frag | IDF1 | HOTA | Low-vis matched | Low-vis recall %'])
        for r in group:
            report.append(f"{r['threshold']:g} | {int(r['FP'])} | {int(r['FN'])} | {int(r['IDSW'])} | {int(r['Frag'])} | {r['IDF1']:.4f} | {r['HOTA']:.4f} | {int(r['low_visibility_matched'])} | {r['low_visibility_recall_pct']:.4f}")
        report.append('0.08 ကို 0.10 နှင့် နှိုင်းယှဉ်ခြင်း:')
        delta=[]
        for k in ('FP','FN','IDSW','Frag','IDF1','HOTA','low_visibility_matched'):
            d=new[k]-base[k]
            report.append(f'{k}: {d:+.4f}' if k in ('IDF1','HOTA') else f'{k}: {int(d):+d}')
            delta.append(f'{k} {d:+.4f}' if k in ('IDF1','HOTA') else f'{k} {int(d):+d}')
        for metric,fn in (('IDF1',max),('HOTA',max),('FP',min),('FN',min),('IDSW',min),('Frag',min)):
            value=fn(r[metric] for r in group)
            floors=' / '.join(f"{r['threshold']:g}" for r in group if abs(r[metric]-value)<1e-10)
            winners.append(dict(benchmark=benchmark,metric=metric,best_value=value,thresholds=floors))
            report.append(f'{metric} အကောင်းဆုံး threshold: {floors}')
        per_scene=[]
        for s in [r for r in rows if r['benchmark']==benchmark and r['threshold']==.08 and r['sequence']!='COMBINED_SEQ']:
            old=next(r for r in rows if r['benchmark']==benchmark and r['threshold']==.10 and r['sequence']==s['sequence'])
            per_scene.append(s['HOTA']-old['HOTA'])
            report.append(f"{s['sequence']}: 0.08 vs 0.10 HOTA {s['HOTA']-old['HOTA']:+.4f}, IDF1 {s['IDF1']-old['IDF1']:+.4f}")
        report.append(f"HOTA: ပိုကောင်း scene {sum(d>1e-10 for d in per_scene)}၊ ပိုဆိုး scene {sum(d< -1e-10 for d in per_scene)}၊ တူညီ {sum(abs(d)<=1e-10 for d in per_scene)}")
        cache=[r for r in cache_rows if r['benchmark']==benchmark]
        added=sum(r['added_below_010'] for r in cache)
        newlow=sum(int(r['low_outputs']) for r in stages if r['benchmark']==benchmark and r['threshold']=='0.08')
        oldlow=sum(int(r['low_outputs']) for r in stages if r['benchmark']==benchmark and r['threshold']=='0.1')
        report.append(f'အသစ်ရရှိသော score 0.08–0.10 အောက် detection boxes: {added:,}')
        report.append(f'Low-stage tracking outputs စုစုပေါင်း: 0.08 = {newlow:,}; 0.10 = {oldlow:,}။ ကွာခြားမှုသည် trajectory ပြောင်းလဲမှုများပါဝင်သဖြင့် အသစ်ရရှိသော မှန်ကန်သည့်လူအရေအတွက်ဟု မယူဆရပါ။')
        report.append('')
        headers=['Threshold','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑','Low-vis recall % ↑']
        keys=['threshold','FP','FN','IDSW','Frag','IDF1','HOTA','low_visibility_recall_pct']
        best=max(r['HOTA'] for r in group)
        tr=[]
        for r in group:
            cells=[]
            for k in keys:
                v=f"{r[k]:g}" if k=='threshold' else (f"{r[k]:.4f}" if k in ('IDF1','HOTA','low_visibility_recall_pct') else f"{int(r[k]):,}")
                cells.append('<td>'+v+'</td>')
            tr.append(('<tr class="best">' if r['HOTA']==best else '<tr>')+''.join(cells)+'</tr>')
        sections.append(f'<section><h2>{benchmark}</h2><div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join(tr)+'</tbody></table></div><p><b>0.08 vs 0.10:</b> '+', '.join(delta)+'.</p></section>')
        for j,metric in enumerate(('IDF1','HOTA','FP','FN')):
            ax=axes[bi,j];values=[r[metric] for r in group]
            ax.plot(FLOORS,values,'o-',color=colors[bi],linewidth=2)
            ax.set_xticks(FLOORS,[f'{v:g}' for v in FLOORS],rotation=45)
            ax.set_title(f'{benchmark} | {metric} '+('higher is better' if metric in ('IDF1','HOTA') else 'lower is better'))
            ax.set_xlabel('Minimum low-score confidence');ax.grid(axis='y',alpha=.2)
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            ax.margins(x=.12,y=.22)
            for idx in (0,1,5):
                y=values[idx]
                ax.annotate(f'{y:.3f}' if metric in ('IDF1','HOTA') else f'{int(y):,}',(FLOORS[idx],y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
    fig.suptitle('Six fixed low-score thresholds | Fresh shared detections down to 0.08\nOriginal model and tracking settings; development data; audited IDF1',fontsize=14)
    fig.savefig(OUT/'six_threshold_comparison.png',dpi=180);plt.close(fig)
    write('comparison_six_thresholds.csv',combined)
    write('deltas_vs_010.csv',differences)
    write('best_by_metric.csv',winners)
    report+=['နားလည်ရလွယ်သော အဓိပ္ပာယ်',
        '0.08 သည် box ပိုများများကို matching အတွက် စဉ်းစားခွင့်ပေးခြင်းသာ ဖြစ်သည်။ Box အားလုံးကို track အဖြစ် လက်ခံခြင်း မဟုတ်ပါ။',
        'တကယ့်လူ box အသစ်ရလျှင် FN လျော့နိုင်သည်။ မှားသော box နှင့် ID matching ပါလာလျှင် FP/identity errors တိုးနိုင်သည်။',
        'FN လျော့ခြင်းတစ်ခုတည်း သို့မဟုတ် FP လျော့ခြင်းတစ်ခုတည်းဖြင့် နည်းလမ်းအကောင်းဆုံးဟု မဆုံးဖြတ်ပါနှင့်။ IDF1၊ HOTA၊ IDSW၊ Frag ကိုပါ အတူကြည့်ပါ။',
        'IDF1/HOTA ကွာခြားမှုများမှာ percentage points ဖြစ်သည်။ Statistical significance ကို မတွက်ထားပါ။',
        'စမ်းထားသမျှထဲတွင် အကောင်းဆုံးကို ရွေးခြင်းသာ ဖြစ်သည်။ အခြေအနေအားလုံးအတွက် အကောင်းဆုံး threshold ဖြစ်ကြောင်း သက်သေမဟုတ်ပါ။']
    text='\n'.join(report)+'\n';(OUT/'report_burmese.txt').write_text(text)
    fonts=[]
    for i,w in ((6,'400'),(1,'700')):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=i);buf=io.BytesIO();font.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{w};}}')
    image=base64.b64encode((OUT/'six_threshold_comparison.png').read_bytes()).decode()
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Threshold 0.08 စမ်းသပ်မှု</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;background:#eef3f5;color:#173743;line-height:1.95;margin:0}main{max-width:1150px;margin:30px auto;background:white;border-radius:20px;padding:32px}h1,h2{color:#176978}.note{background:#e6f4ee;padding:20px;border-left:5px solid #137d89}section{margin:28px 0}table{border-collapse:collapse;width:100%;font-family:Arial,Myanmar,sans-serif;font-size:14px}th,td{padding:13px 9px;border-bottom:1px solid #d7e4e8;text-align:right;white-space:nowrap}th{background:#205e6b;color:white}.best{background:#e0f2e9;font-weight:bold}.scroll{overflow-x:auto}img{width:100%;height:auto}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}@media(max-width:650px){main{padding:18px;margin:0}h1{font-size:24px}}
</style><main><h1>Threshold 0.08 စမ်းသပ်မှု</h1><div class="note">Threshold ၆ ခုကို တူညီသော .08 detection cache ဖြင့် နှိုင်းယှဉ်ထားပါတယ်။ HOTA အမြင့်ဆုံး row ကို အစိမ်းရောင်ပြထားပါတယ်။ FP/FN/IDSW/Frag နည်းလေကောင်းလေ၊ IDF1/HOTA များလေကောင်းလေပါ။</div>'''+''.join(sections)+f'<section><img alt="Six threshold results" src="data:image/png;base64,{image}"></section><section><h2>အသေးစိတ်ရှင်းလင်းချက်</h2><pre>'+html.escape(text)+'</pre></section></main></html>'
    (OUT/'report_burmese.html').write_text(doc)
    checks.update(combined_counts_verified=True,all_six_floors_present=True,all_eleven_cache_records_present=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(text)

if __name__=='__main__':main()

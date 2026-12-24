"""Label recovery observations offline and report the controlled comparison."""
from collections import Counter,defaultdict
import base64
import csv
import html
import importlib.util
import io
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('recovery_report_context',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
OUT=c.OUT

def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def main():
    metrics=list(csv.DictReader((OUT/'combined_metrics.csv').open()))
    assert len(metrics)==6
    bymetric={(r['benchmark'],r['variant']):r for r in metrics}
    refs={(r['benchmark'],r['sequence'],r['variant']):r for r in csv.DictReader((OUT/'metrics.csv').open())}
    stages=list(csv.DictReader((OUT/'stage_counts.csv').open()))
    events=list(csv.DictReader((OUT/'recovery_events.csv').open()))
    event_groups=defaultdict(list)
    for row in events:event_groups[row['benchmark'],row['sequence'],row['variant']].append(row)
    labelled=[];outcomes=defaultdict(Counter)
    for benchmark,root,infos in c.m.datasets():
        cls,evaluators=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/'gt'),TRACKERS_FOLDER=str(OUT/benchmark/'trackers'),TRACKERS_TO_EVAL=['recovery_iou','recovery_mahalanobis'],
            BENCHMARK=benchmark,SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
            SEQ_INFO={i['name']:i['frames'] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info['name']
            for variant in ('recovery_iou','recovery_mahalanobis'):
                data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant,scene),'pedestrian')
                matches={}
                evaluators[0].observe_match=lambda f,t,g,i,s:matches.__setitem__((f,t),(g,i,s))
                result=evaluators[0].eval_sequence(data)
                ref=refs[benchmark,scene,variant]
                assert int(result['CLR_FP'])==int(ref['FP']) and int(result['CLR_FN'])==int(ref['FN'])
                previous={};last_before={}
                for (f,t),value in sorted(matches.items()):
                    last_before[f,t]=previous.get(t)
                    previous[t]=value[0]
                for row in event_groups[benchmark,scene,variant]:
                    f,t=int(row['frame']),int(row['track_id'])
                    match=matches.get((f,t));prior=last_before.get((f,t))
                    if t not in data['original_tracker_ids'][f-1]:label='removed_in_preprocessing'
                    elif match is None:label='CLEAR_FP'
                    else:label='CLEAR_TP'
                    outcomes[benchmark,variant][label]+=1
                    labelled.append(dict(row,outcome=label,gt_id=match[0] if match else None,
                        gt_iou=match[1] if match else None,clear_id_switch=match[2] if match else None,
                        previous_CLEAR_gt=prior,same_gt_as_last_CLEAR_match=(prior==match[0]) if prior is not None and match else None))
            print(benchmark,scene,'recovery outputs labelled offline',flush=True)
    c.c.write(OUT/'labelled_recovery_events.csv',labelled)
    outcome_rows=[]
    for (benchmark,variant),v in outcomes.items():
        total=sum(v.values())
        expected=sum(int(r['recovery']) for r in stages if r['benchmark']==benchmark and r['variant']==variant)
        assert total==expected
        tp,fp=v['CLEAR_TP'],v['CLEAR_FP']
        outcome_rows.append(dict(benchmark=benchmark,variant=variant,total=total,TP=tp,FP=fp,ignored=v['removed_in_preprocessing'],
            evaluated_recovery_precision_pct=100*tp/(tp+fp) if tp+fp else 0))
    c.c.write(OUT/'recovery_outcomes.csv',outcome_rows)
    text=['PRETRAINED DETECTOR + ကိုယ်ပိုင် TRACKER — အဆင့် ၁ စမ်းသပ်မှု',
        'Detector: pretrained YOLOX-S။ Tracker: ကိုယ်တိုင်တည်ဆောက်သော OpenCV Kalman + IoU/Hungarian + lifecycle code (AI အကူအညီပါဝင်သည်)။',
        'Detector ကို ပြန် train မလုပ်ပါ။ OpenCV က KalmanFilter ကို ပေးပြီး SciPy က Hungarian assignment ကို ပေးသည်။ Matching flow နှင့် track rules ကို custom code ဖြင့် ဆက်စပ်ထားသည်။',
        'MOT17 scene ၇ ခု၊ MOT20 scene ၄ ခု၊ 14,247 frames ကို method ၃ ခုဖြင့် စမ်းထားသည်။ နှစ်ခုလုံး ယခင်ကြည့်ပြီးသား development data ဖြစ်သည်။',
        'ဒီစမ်းသပ်မှုမှာ low threshold .10 တစ်ခုတည်းကို method အားလုံးနှင့် dataset နှစ်ခုလုံးမှာ သုံးသည်။ ယခင် threshold tuning နှင့် မရောပါ။',
        'Baseline: high boxes နှင့် active-low matching သာရှိ။',
        'Recovery IoU: frame တစ်ခုလွတ်ပြီးနောက် confirmed track ကို unused low box နှင့် IoU .50 ရှိလျှင် ပြန်ချိတ်။',
        'Recovery Mahalanobis: တူညီသော recovery အပေါ် predicted P_pre နှင့် R ပါသည့် center uncertainty gate ကို ထပ်စစ်။',
        'High score .60 / high IoU .30 / active-low IoU .50 / low floor .10 / original Kalman Q/R တူညီသည်။',
        'Low-score box နဲ့ ID အသစ် မစတင်ပါ။ Active tracks က boxes ကို ဦးစားပေးရသည်။ Recovery သည် တစ် frame ကြားလွတ်ခြင်းကိုသာ ခွင့်ပြုသည်။',
        'ဥပမာ: frame 1–2 high → ID အတည်ပြု; frame 3 လွတ်; frame 4 low box ပြန်ရ → recovery စမ်း; frame 5 မှာ active-low အဖြစ် ဆက်ချိတ်နိုင်။',
        'GT ကို tracker ထဲ မထည့်ပါ။ Recovery TP/FP label ကို evaluation အပြီးမှာသာ GT ဖြင့် စစ်သည်။','']
    sections=[];deltas=[]
    for benchmark in ('MOT17','MOT20'):
        base=bymetric[benchmark,'baseline'];data=[]
        text.extend([benchmark,'method | FP | FN | IDSW | Frag | IDF1 | HOTA'])
        for name in c.custom.VARIANTS:
            r=bymetric[benchmark,name]
            row=[name,*[f"{int(r[k]):,}" for k in ('FP','FN','IDSW','Frag')],*[f"{float(r[k]):.4f}" for k in ('IDF1','HOTA')]]
            data.append(row);text.append(' | '.join(row))
            deltas.append(dict(benchmark=benchmark,variant=name,**{f'delta_{k}_vs_baseline':float(r[k])-float(base[k]) for k in ('FP','FN','IDSW','Frag','IDF1','HOTA')}))
        notes=[]
        for name in ('recovery_iou','recovery_mahalanobis'):
            o=next(r for r in outcome_rows if r['benchmark']==benchmark and r['variant']==name)
            notes.append(f"{name}: recovery outputs {o['total']:,}; TP {o['TP']:,}; FP {o['FP']:,}; ignore {o['ignored']:,}; evaluated precision {o['evaluated_recovery_precision_pct']:.2f}%")
        gate=sum(int(r['motion_rejected_edges']) for r in stages if r['benchmark']==benchmark and r['variant']=='recovery_mahalanobis')
        edges=sum(int(r['iou_score_eligible_edges']) for r in stages if r['benchmark']==benchmark and r['variant']=='recovery_mahalanobis')
        notes.append(f'Mahalanobis recovery gate: IoU/score eligible edges {edges:,} ထဲမှ {gate:,} ကို ပယ်သည်။ Edge အရေအတွက်သည် တစ်ခုချင်းစီ၏ FP correction အရေအတွက် မဟုတ်ပါ။')
        text.extend(notes+[''])
        sections.append(f'<section><h2>{benchmark}</h2>'+table(['Method','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑'],data)+'<ul>'+''.join('<li>'+html.escape(n)+'</li>' for n in notes)+'</ul></section>')
    c.c.write(OUT/'deltas_vs_baseline.csv',deltas)
    text+=['ရလဒ်ကို ဖတ်ပုံ',
        'FN လျော့ခြင်းက လူကို လွတ်တာနည်းလာခြင်း ဖြစ်သည်။ FP/IDSW/Frag တိုးခြင်းက အခြားအမှား ပိုဖြစ်လာခြင်း ဖြစ်နိုင်သည်။ IDF1/HOTA နှင့် အတူကြည့်ရမည်။',
        'Recovery TP သည် ပြန်ချိတ်သည့် frame အတွက် local outcome ဖြစ်သည်။ Sequence တစ်ခုလုံး FN/IDF1 ပြောင်းလဲမှုသည် နောက် frames များ၏ track history ပါဝင်သောကြောင့် recovery event count နှင့် မတူနိုင်ပါ။',
        'Mahalanobis သည် uncertainty ကို ထည့်စဉ်းစားသော်လည်း လူ၏ appearance/physical identity ကို မသိပါ။ Geometrically plausible မှားသော box ကို ဖြတ်ခွင့်ပေးနိုင်သည်။',
        'ဒီနည်းက usable detection box မရှိသော FN များကို မဖြေရှင်းပါ။ Track မတည်ဆောက်ဖူးခြင်းနှင့် ကြာကြာပျောက်ပြီး expire ဖြစ်ခြင်း အားလုံးကိုလည်း မဖြေရှင်းပါ။',
        'ရလဒ်ကို ပိုကောင်းသွားပြီဟု score တစ်ခုတည်းအပေါ်မူတည်၍ မကောက်ချက်ချပါ။ ဒီ fixed-.10 configuration အတွက် controlled ablation အဖြစ် တင်ပြပါ။',
        'Uncertainty gate cutoff 5.991 သည် nominal 2D chi-square threshold ဖြစ်သည်။ Actual 95% coverage ကို calibrate လုပ်ထားခြင်း မဟုတ်ပါ။',
        'ယခင်က gap recovery ကို လေ့လာထားပြီးဖြစ်သည်။ ယခုမှာ fixed-.10 controls နှင့် recovery-only uncertainty gate ကို သီးသန့်စစ်ခြင်းဖြစ်ပြီး method အသစ်အဖြစ် novelty မကြေညာပါ။']
    (OUT/'report_burmese.txt').write_text('\n'.join(text)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),constrained_layout=True)
    labels=['Baseline','IoU recovery','Uncertainty recovery'];colors=['#6f8793','#178391','#b65070']
    for bi,benchmark in enumerate(('MOT17','MOT20')):
        for j,key in enumerate(('IDF1','HOTA','Frag')):
            ax=axes[bi,j];values=[float(bymetric[benchmark,n][key]) for n in c.custom.VARIANTS]
            ax.plot(range(3),values,'-',color='#78909c',linewidth=1)
            ax.scatter(range(3),values,c=colors,s=65,zorder=3)
            ax.set_xticks(range(3),labels,rotation=15);ax.set_title(f'{benchmark} | {key} '+('lower is better' if key=='Frag' else 'higher is better'))
            ax.grid(axis='y',alpha=.2);ax.margins(x=.18,y=.3);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            for x,y in enumerate(values):ax.annotate(f'{y:.3f}' if key!='Frag' else f'{int(y):,}',(x,y),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
    fig.suptitle('Pretrained YOLOX-S + custom tracker | Fixed low-score floor 0.10\nOne-missed-frame recovery, identical detections and Kalman settings',fontsize=14)
    fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
    fonts=[]
    for i,w in ((6,'400'),(1,'700')):
        f=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=i);buf=io.BytesIO();f.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{w};}}')
    image=base64.b64encode((OUT/'comparison.png').read_bytes()).decode()
    flow='<div class="flow">Video frame → Pretrained YOLOX-S → Boxes + scores → Kalman prediction → High matching → Active-low matching → Optional lost recovery → Track IDs</div>'
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pretrained detector + ကိုယ်ပိုင် tracker</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;line-height:2;background:#eef3f5;color:#173743;margin:0}main{max-width:1140px;margin:28px auto;padding:32px;background:white;border-radius:20px}h1,h2{color:#176978}.note,.flow{padding:18px;background:#e7f5f0;border-left:5px solid #137d89;margin:20px 0}.flow{font-family:Arial,sans-serif;font-weight:bold}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:12px 9px;border-bottom:1px solid #d4e2e7;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#205e6b;color:white}section{margin:30px 0}img{width:100%;height:auto}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}@media(max-width:650px){main{margin:0;padding:16px}h1{font-size:24px}}
</style><main><h1>Pretrained detector + ကိုယ်ပိုင် tracker</h1><div class="note">Detector ကို မပြောင်းဘဲ track rules ကို ကိုယ်တိုင်ရေးပြီး စမ်းထားပါတယ်။ Method အားလုံးမှာ low threshold 0.10 တူညီပါတယ်။ OpenCV Kalman နဲ့ SciPy Hungarian ကို အသုံးပြုထားပြီး code တည်ဆောက်မှုမှာ AI အကူအညီ ပါဝင်ပါတယ်။</div>'''+flow+''.join(sections)+f'<img alt="Three recovery methods" src="data:image/png;base64,{image}"><h2>လုပ်ငန်းစဉ်နှင့် ကန့်သတ်ချက်များ</h2><pre>'+html.escape('\n'.join(text))+'</pre></main></html>'
    (OUT/'report_burmese.html').write_text(doc)
    checks=json.loads((OUT/'checks.json').read_text());checks.update(recovery_events_offline_labelled=True,recovery_label_counts_match_stage_totals=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('\n'.join(text))

if __name__=='__main__':main()

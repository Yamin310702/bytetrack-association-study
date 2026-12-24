"""Offline CLEAR outcome diagnostics and an illustrated Burmese research report."""
from collections import Counter,defaultdict
import base64
import csv
import html
import io
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/threshold-sweep-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import compare_all_six as x
c=x.c;m=x.m;OUT=x.OUT
NAMES=x.NAMES
LABEL={**{n:f'{v:g}' for n,v in x.FLOORS.items()},'recency_adaptive':'Recency adaptive','context_adaptive':'Context adaptive (new)'}
FIELDS=('FP','FN','IDSW','Frag','IDF1','HOTA')

def read(p):return list(csv.DictReader(p.open()))
def table(headers,rows):
    esc=lambda s:html.escape(str(s))
    return '<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+esc(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def fmt(k,v):return f'{float(v):.4f}' if k in ('IDF1','HOTA') else f'{int(v):,}'
def signed(k,v):return f'{float(v):+.4f}' if k in ('IDF1','HOTA') else f'{int(v):+,}'
def image(path):return '<img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'

def diagnose(rows):
    lookup={(r['benchmark'],r['sequence'],r['variant']):r for r in rows}
    selected=defaultdict(list)
    for r in read(HERE/'results/selected_low.csv'):selected[r['benchmark'],r['sequence'],'context_adaptive'].append(r)
    for r in read(HERE.parent/'professor_aligned_study/results/baseline_selected_low.csv'):
        if r['variant']=='iou_adaptive':selected[r['benchmark'],r['sequence'],'recency_adaptive'].append(r)
    outcomes=[];coverage=[]
    for benchmark,root,infos in m.datasets():
        cls,metrics=m.study.evaluator_modules(m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/'gt'),TRACKERS_FOLDER=str(OUT/benchmark/'trackers'),
            TRACKERS_TO_EVAL=['recency_adaptive','context_adaptive'],BENCHMARK=benchmark,SPLIT_TO_EVAL='train',
            SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={i['name']:i['frames'] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info['name'];sets={}
            for variant in ('recency_adaptive','context_adaptive'):
                data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant,scene),'pedestrian')
                matched={}
                metrics[0].observe_match=lambda f,t,g,i,s:matched.__setitem__((f,t),(g,i,s))
                clear=metrics[0].eval_sequence(data)
                for a,b in (('CLR_FP','FP'),('CLR_FN','FN'),('IDSW','IDSW'),('Frag','Frag')):
                    assert int(clear[a])==int(lookup[benchmark,scene,variant][b])
                sets[variant]={(f,g) for (f,t),(g,i,s) in matched.items()}
                counts=defaultdict(Counter)
                for r in selected[benchmark,scene,variant]:
                    frame,tid=int(r['frame']),int(r['track_id']);match=matched.get((frame,tid))
                    previous=matched.get((frame-1,tid))
                    if tid not in data['original_tracker_ids'][frame-1]:label='ignored_preprocessing'
                    elif match is None:label='CLEAR_FP'
                    elif previous is None:label='matched_no_previous_frame_GT'
                    elif previous[0]==match[0]:label='same_GT_as_previous_frame'
                    else:label='different_GT_from_previous_frame'
                    band='weak_010_015' if float(r['score'])<.15 else 'other_low_015_060'
                    counts[band].update(total=1,**{label:1})
                for band,values in counts.items():outcomes.append(dict(benchmark=benchmark,sequence=scene,variant=variant,band=band,**values))
            old,new=sets['recency_adaptive'],sets['context_adaptive']
            gained,lost=len(new-old),len(old-new)
            assert lost-gained==int(lookup[benchmark,scene,'context_adaptive']['FN'])-int(lookup[benchmark,scene,'recency_adaptive']['FN'])
            coverage.append(dict(benchmark=benchmark,sequence=scene,gained_GT_observations=gained,lost_GT_observations=lost,net_FN_change=lost-gained))
            print(benchmark,scene,'CLEAR low-score outcomes and paired GT coverage checked',flush=True)
    c.write(OUT/'low_score_outcomes.csv',outcomes);c.write(OUT/'paired_GT_coverage.csv',coverage)
    return outcomes,coverage

def main():
    rows=read(OUT/'metrics.csv');lookup={(r['benchmark'],r['sequence'],r['variant']):r for r in rows}
    assert len(rows)==104
    deltas=[]
    for r in rows:
        baseline=lookup[r['benchmark'],r['sequence'],'recency_adaptive']
        deltas.append(dict(benchmark=r['benchmark'],sequence=r['sequence'],variant=r['variant'],
            **{'delta_'+k:float(r[k])-float(baseline[k]) for k in FIELDS}))
    c.write(OUT/'deltas_vs_recency.csv',deltas)
    outcomes,coverage=diagnose(rows)
    filtered=read(HERE/'results/filtered_recency_pairs.csv')
    best=[]
    for benchmark,_,infos in m.datasets():
        for scene in [i['name'] for i in infos]+['COMBINED_SEQ']:
            candidates=[lookup[benchmark,scene,n] for n in x.FLOORS]
            winners={}
            for key in FIELDS:
                values=[float(r[key]) for r in candidates]
                value=(max if key in ('IDF1','HOTA') else min)(values)
                winners[key]=' / '.join(LABEL[r['variant']] for r in candidates if abs(float(r[key])-value)<1e-8)
            best.append(dict(benchmark=benchmark,sequence=scene,**{f'best_fixed_{k}':v for k,v in winners.items()}))
    c.write(OUT/'retrospective_best_fixed.csv',best)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    colors={'recency_adaptive':'#bd526b','context_adaptive':'#087e83'}
    for row,benchmark in enumerate(('MOT17','MOT20')):
        fixed=[lookup[benchmark,'COMBINED_SEQ',n] for n in x.FLOORS]
        xs=list(x.FLOORS.values())
        for col,key in enumerate(('IDF1','HOTA')):
            ax=axes[row,col];ax.plot(xs,[float(r[key]) for r in fixed],'-o',color='#243b60',label='Six fixed floors')
            for name,color in colors.items():ax.axhline(float(lookup[benchmark,'COMBINED_SEQ',name][key]),color=color,ls='--' if name=='recency_adaptive' else ':',label=LABEL[name])
            ax.set_title(f'{benchmark}: {key} (higher is better)');ax.set_xlabel('Low-score floor');ax.set_ylabel(f'{key} (%)');ax.grid(alpha=.15);ax.set_xticks(xs);ax.tick_params(axis='x',labelsize=8,labelrotation=45)
        ax=axes[row,2]
        for name in NAMES:
            r=lookup[benchmark,'COMBINED_SEQ',name];color=colors.get(name,'#243b60')
            ax.scatter(int(r['FP']),int(r['FN']),color=color,s=40)
            offset=(4,3)
            if name=='fixed015':offset=(-9,12)
            elif name=='context_adaptive':offset=(6,-12)
            elif name=='recency_adaptive':offset=(8,0)
            elif name=='fixed012' and benchmark=='MOT17':offset=(4,-14)
            ax.annotate(LABEL[name] if name in x.FLOORS else ('R' if name=='recency_adaptive' else 'C'),(int(r['FP']),int(r['FN'])),xytext=offset,textcoords='offset points',fontsize=8)
        ax.set_title(f'{benchmark}: FP / FN tradeoff');ax.set_xlabel('FP (lower is better)');ax.set_ylabel('FN (lower is better)');ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,loc='best');fig.suptitle('Same original detector and custom tracker | 11 complete scenes | R: recency, C: context',fontsize=13)
    fig.savefig(OUT/'eight_method_comparison.png',dpi=160);plt.close(fig)
    fonts=[]
    for index,weight in ((6,400),(1,700)):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=index);stream=io.BytesIO();font.save(stream)
        fonts.append("@font-face{font-family:Myanmar;font-weight:"+str(weight)+";src:url(data:font/ttf;base64,"+base64.b64encode(stream.getvalue()).decode()+")}")
    sections=[]
    def section(title,body):sections.append('<section><h2>'+title+'</h2>'+body+'</section>')
    p=lambda s:'<p>'+s+'</p>'
    note=lambda s:'<div class="note">'+s+'</div>'
    section('၁။ အဓိကရလဒ်',note('<b>Threshold ၆ ခုလုံးနှင့် adaptive နည်းလမ်း ၂ ခုကို နှိုင်းယှဉ်ပြီးပါပြီ။</b><br>Rule အသစ်သည် FP ကို dataset နှစ်ခုလုံးတွင် လျှော့ပြီး ID ဆက်ထိန်းမှုပါ တိုးတက်စေသည်ဆိုသော hypothesis ကို ယခုရလဒ်များက မထောက်ခံပါ။')+
        p('MOT17 တွင် fixed 0.13 က combined IDF1 နှင့် HOTA အမြင့်ဆုံးဖြစ်သည်။ MOT20 တွင် fixed 0.08 က အမြင့်ဆုံးဖြစ်သည်။ သို့သော် FP၊ FN၊ IDSW၊ Frag အားလုံးအတွက် တစ်ပြိုင်တည်း အကောင်းဆုံး threshold တစ်ခု မရှိပါ။')+
        p('ဤရလဒ်များသည် ကိုယ်ပိုင် ByteTrack-style tracker အတွက် ဖြစ်သည်။ Official ByteTrack paper ၏ ရလဒ်ဟု မသတ်မှတ်ရပါ။ AI အကူအညီဖြင့် ရေးသားထားသော project code တွင် pretrained YOLOX-S၊ OpenCV KalmanFilter နှင့် SciPy assignment ကို အသုံးပြုထားသည်။'))
    section('၂။ Professor feedback နှင့် ဒီစမ်းသပ်မှု',table(['ဆရာ့မေးခွန်း','လုပ်ထားသောအရာ'],[
        ['Core algorithm ကို ကိုယ်တိုင်စစ်ဆေးရန်','ကိုယ်ပိုင် OpenCV + YOLOX-S + Kalman + IoU tracker၊ lifecycle controls နှင့် full-scene replay'],
        ['Low-score boxes သုံးရင်း FP တိုးမှုကို ထိန်းရန်','Fixed floors ၆ မျိုး၊ recency adaptive နှင့် ambiguity-aware context adaptive နှိုင်းယှဉ်'],
        ['Motion distance မကောင်းရသည့်အကြောင်းရင်း','အရင် professor_aligned_study တွင် R-normalized Euclidean နှင့် P+R Mahalanobis ကို စမ်းပြီးဖြစ်သည်'],
        ['Track state အလိုက် threshold ပြောင်းရန်','နောက်ဆုံး high-score match အချိန်နှင့် ပြိုင်ဘက် matching ambiguity ပေါ်မူတည်သော rule အသစ်']])+
        p('ဆရာ့ feedback ကို လိုက်နာခြင်းသည် FN သုညဖြစ်အောင်လုပ်ရမည်ဟု မဆိုလိုပါ။ အကျိုးရှိသော low-score boxes ကို ထိန်းထားပြီး FP နှင့် ID အမှားများအကြား tradeoff ကို အထောက်အထားဖြင့် ရှင်းပြနိုင်ရန် ဖြစ်သည်။ Negative result လည်း သုတေသနတွေ့ရှိချက်တစ်ခုဖြစ်သည်။'))
    section('၃။ တူညီအောင် ထိန်းထားသည့်အချက်များ',table(['အချက်','သတ်မှတ်ချက်'],[
        ['Dataset','MOT17 7 scenes / 5,316 frames; MOT20 4 scenes / 8,931 frames; စုစုပေါင်း 14,247 frames'],
        ['Detector','မူလ pretrained YOLOX-S model၊ 640×640 input၊ NMS IoU 0.50'],
        ['Shared detections','နည်းလမ်း ၈ ခုလုံးသည် တူညီသော 0.08-floor detection cache ကိုသုံးသည်'],
        ['High-score matching','Score ≥ 0.60၊ IoU ≥ 0.30'],
        ['Low-score matching','Score < 0.60၊ IoU ≥ 0.50၊ အရင် frame တွင်တွေ့ထားသော confirmed tracks သာ'],
        ['Track initialization','High-score box မှ tentative track၊ နောက် frame high-score match ဖြင့် confirm'],
        ['Kalman / lifecycle','မူလ Q/R၊ FPS နှင့်ညီသော 1-second buffer၊ high-score reactivation တူညီ'],
        ['GT အသုံးပြုပုံ','Offline evaluation တွင်သာ သုံးသည်။ Tracking ဆုံးဖြတ်ချက်ထဲ မသုံးပါ']])+
        p('Detector ကို ပြန်လေ့ကျင့်ခြင်း၊ appearance model၊ extra motion gate၊ low-gap recovery တို့ကို ဒီစမ်းသပ်မှုတွင် မပေါင်းထားပါ။ Video frames မကျော်ထားပါ။ တူညီသော detections ဖြင့် tracking ကို သီးခြားနှိုင်းယှဉ်နိုင်ရန် cache replay ပြုလုပ်ထားခြင်းဖြစ်သည်။'))
    section('၄။ Threshold ၆ ခုကို ဘယ်လိုသုံးသလဲ',p('Fixed floor ဆိုသည်မှာ low-score matching တွင် လက်ခံနိုင်သည့် အနိမ့်ဆုံး detection confidence ဖြစ်သည်။ ဥပမာ floor 0.12 ဆိုလျှင် 0.12 ≤ score < 0.60 ကိုသာ low stage တွင် စဉ်းစားသည်။ Confidence စည်းမျဉ်း ဖြတ်သော်လည်း IoU နှင့် assignment ကိုပါ ဖြတ်ရသေးသည်။')+
        table(['နည်းလမ်း','Low-score floor'],[[f'Fixed {v:g}',f'{v:g}'] for v in x.FLOORS.values()]+[
            ['Recency adaptive','နောက်ဆုံး high-score match မှ 2 frames အတွင်း: 0.10၊ ထို့နောက်: 0.15'],
            ['Context adaptive အသစ်','Recent + matching ရှင်းလင်းလျှင် 0.10၊ မဟုတ်လျှင် pair အလိုက် 0.15']])+
        note('ခြောက်ခုလုံးကို frame တစ်ခုမှာ တစ်ပြိုင်တည်း threshold အဖြစ် ထည့်သုံးခြင်း မဟုတ်ပါ။ Tracker ကို တူညီသော scene အစမှ ပြန်စပြီး setting တစ်ခုချင်းစီကို သီးခြား run ထားခြင်းဖြစ်သည်။ Adaptive rule အသစ်တွင်လည်း threshold ၆ ခုကို အလိုအလျောက်ရွေးသည့် policy မပါပါ။'))
    section('၅။ Rule အသစ်ကို လွယ်လွယ်နားလည်ရန်',p('Score 0.12 ရသော box တစ်ခုရှိသည်ဟု ယူဆပါ။ Recent high-score history ရှိပြီး ယင်း box ကို track တစ်ခုနှင့် ရှင်းရှင်းလင်းလင်း ချိတ်နိုင်မှ floor 0.10 သုံးသည်။ ပြိုင်ဘက် match နှင့် အလွန်နီးနေလျှင် floor 0.15 သို့ မြှင့်ထားသဖြင့် ထို 0.12 box ကို ပယ်သည်။')+
        '<div class="flow">Low-score candidate pair<br>↓<br>နောက်ဆုံး high-score match ≤ 2 frames လား?<br>နှစ်ဖက်စလုံး၏ အကောင်းဆုံး IoU match လား?<br>နှစ်ဖက်စလုံး၏ best − second-best IoU ≥ 0.10 လား?<br>↓<br><b>အားလုံး ဟုတ် → floor 0.10 &nbsp; | &nbsp; မဟုတ် → floor 0.15</b></div>'+
        p('ပြိုင်ဘက်စာရင်းကို IoU ≥ 0.50၊ score ≥ 0.10 ရှိသော active low-stage candidates များမှ တည်ဆောက်သည်။ ပြိုင်ဘက်ဒုတိယတစ်ခု မရှိလျှင် second IoU ကို 0 သတ်မှတ်သည်။ တန်ဖိုးတူလျှင် ambiguous ဟုယူသည်။ Score ≥ 0.15 ရှိသော low box သည် ဤ ambiguity စည်းမျဉ်းကြောင့် ပယ်ခံရခြင်းမရှိပါ။ နောက်ဆုံး matching သည် မူလ Hungarian objective အတိုင်း ဖြစ်သည်။')+
        table(['ရှင်းလင်းရန် ဥပမာ','ဆုံးဖြတ်ချက်'],[
            ['Recent၊ score 0.12၊ IoU 0.80၊ second 0.60၊ နှစ်ဖက် mutual best','Margin 0.20: floor 0.10 → လက်ခံနိုင်'],
            ['Recent၊ score 0.12၊ IoU 0.80၊ second 0.75','Margin 0.05: floor 0.15 → ပယ်'],
            ['Recent၊ score 0.20၊ IoU 0.80၊ second 0.75','Score ≥ 0.15: ambiguity တစ်ခုတည်းကြောင့် မပယ်'],
            ['High-score match မှ 3 frames ကြာပြီး score 0.12','Floor 0.15 → ပယ်']])+
        p('အထက်က ကိန်းဂဏန်းများသည် rule ရှင်းပြရန် constructed examples ဖြစ်သည်။ အောက်က ရလဒ်ဇယားများသည် real data ရလဒ်ဖြစ်သည်။ Rule သည် exploratory heuristic ဖြစ်ပြီး learned model သို့မဟုတ် အကောင်းဆုံး policy ဟု မဆိုပါ။'))
    for benchmark in ('MOT17','MOT20'):
        section(f'၆။ {benchmark} — နည်းလမ်း ၈ မျိုးရလဒ်',table(['နည်းလမ်း',*FIELDS,'Low-vis recall %'],[
            [LABEL[n],*[fmt(k,lookup[benchmark,'COMBINED_SEQ',n][k]) for k in FIELDS],f"{float(lookup[benchmark,'COMBINED_SEQ',n]['low_visibility_recall_pct']):.4f}"] for n in NAMES])+
            p('FP = မှားထုတ်သော boxes၊ FN = GT ရှိသော်လည်း မချိတ်မိသော observations၊ IDSW = GT လူအတွက် tracking ID ပြောင်းမှု၊ Frag = matched လမ်းကြောင်း ပြတ်ပြီး ပြန်ဆက်မှု ဖြစ်သည်။ ဤလေးခု နည်းလေကောင်းလေ။ IDF1 နှင့် HOTA များလေကောင်းလေ။ Low-vis recall သည် visibility < 0.30 ဖြစ်သော valid pedestrian GT observations အနက် CLEAR matched ဖြစ်သည့် ရာခိုင်နှုန်းဖြစ်သည်။ လူအရေအတွက် သီးသန့်မဟုတ်ပါ။'))
    section('၇။ ပုံဖြင့် နှိုင်းယှဉ်ကြည့်ရန်',image(OUT/'eight_method_comparison.png')+p('Fixed curves ပေါ်က point တစ်ခုစီသည် threshold တစ်ခုစီ၏ full-dataset ရလဒ်ဖြစ်သည်။ R နှင့် C သည် adaptive policies ဖြစ်သည်။ FP/FN chart ၏ ဘယ်ဘက်အောက်သို့ ရောက်လေကောင်းလေ။ IDF1/HOTA ကွာခြားမှု အလွန်သေးသောနေရာများကို chart အမြင့်တစ်ခုတည်းဖြင့် အရေးကြီးသောတိုးတက်မှုဟု မယူဆရပါ။'))
    summary=[]
    for b in ('MOT17','MOT20'):
        old=lookup[b,'COMBINED_SEQ','recency_adaptive'];new=lookup[b,'COMBINED_SEQ','context_adaptive']
        summary.append([b,*[signed(k,float(new[k])-float(old[k])) for k in FIELDS]])
    section('၈။ Rule အသစ်က အရင် adaptive ထက် ကောင်းသလား',table(['Dataset',*['Δ'+k for k in FIELDS]],summary)+
        p('Δ = အသစ် − အရင် adaptive ဖြစ်သည်။ FP/FN/IDSW/Frag အတွက် အနုတ်က ကောင်းသည်။ IDF1/HOTA အတွက် အပေါင်းက ကောင်းသည်။ IDF1/HOTA Δ သည် percentage points ဖြစ်သည်။')+
        note('<b>MOT17:</b> FP −2၊ FN −3 ဖြစ်သော်လည်း IDSW +1၊ Frag +1 ဖြစ်ပြီး IDF1 အနည်းငယ်လျော့သည်။<br><b>MOT20:</b> FP +3၊ FN −2၊ IDSW မပြောင်း၊ Frag −2 ဖြစ်ပြီး IDF1/HOTA နှစ်ခုလုံးလျော့သည်။<br><b>ကောက်ချက်:</b> မူလ hypothesis ကို dataset နှစ်ခုလုံးတွင် မပြည့်မီပါ။ Tiny numerical change ကို robust improvement ဟု မတင်ပြသင့်ပါ။'))
    scene_rows=[]
    for b,_,infos in m.datasets():
        for info in infos:
            s=info['name'];old=lookup[b,s,'recency_adaptive'];new=lookup[b,s,'context_adaptive']
            winners=next(r for r in best if r['benchmark']==b and r['sequence']==s)
            scene_rows.append([s,winners['best_fixed_HOTA'],*[signed(k,float(new[k])-float(old[k])) for k in FIELDS],sum(r['benchmark']==b and r['sequence']==s for r in filtered)])
    section('၉။ Scene တစ်ခုချင်း စစ်ဆေးချက်',table(['Scene','Best fixed HOTA',*['Δ'+k for k in FIELDS],'Local filters'],scene_rows)+
        p('Best fixed HOTA သည် threshold ၆ ခုအတွင်း retrospective ရွေးထားခြင်းဖြစ်သည်။ Test video ကို ကြိုမမြင်ဘဲ အဲဒီ threshold ကို ရွေးနိုင်ပြီဟု မဆိုလိုပါ။ Local filters ဆိုသည်မှာ rule အသစ်၏ လက်ရှိ track history ပေါ်တွင် အရင် recency rule က ချိတ်မည့် pair ကို အသစ်ကပယ်သည့်အကြိမ် ဖြစ်သည်။ အရင် adaptive run ၏ actual FP အရေအတွက်ဟု မတွက်ရပါ။')+
        ''.join('<details><summary>'+html.escape(info['name'])+' — ရလဒ်အပြည့်</summary>'+table(['Method',*FIELDS],[[LABEL[n],*[fmt(k,lookup[b,info['name'],n][k]) for k in FIELDS]] for n in NAMES])+'</details>' for b,_,infos in m.datasets() for info in infos))
    totals=[]
    for b in ('MOT17','MOT20'):
        for name in ('recency_adaptive','context_adaptive'):
            group=[r for r in outcomes if r['benchmark']==b and r['variant']==name and r['band']=='weak_010_015']
            counts=Counter()
            for r in group:
                for k,v in r.items():
                    if k not in ('benchmark','sequence','variant','band'):counts[k]+=int(v)
            fp=counts['CLEAR_FP'];ignored=counts['ignored_preprocessing'];tp=counts['total']-fp-ignored
            totals.append([b,LABEL[name],counts['total'],tp,fp,ignored])
    section('၁၀။ Low-score box များကို GT နှင့် offline စစ်ခြင်း',table(['Dataset','Method','0.10–<0.15 outputs','CLEAR matched','CLEAR FP','Ignore removed'],totals)+
        p('ဒီဇယားက ရွေးထုတ်ပြီးသား weak outputs များ၏ နောက်ဆုံး outcome ကို ပြသည်။ CLEAR matched ဖြစ်ခြင်းက IoU-based match ရခြင်းဖြစ်ပြီး physical identity အမြဲမှန်သည်ဟု အာမမခံပါ။ နည်းလမ်းနှစ်ခု၏ track history နှင့် sample sets ပြောင်းနိုင်သဖြင့် precision တစ်ခုတည်းကို causal improvement ဟု မယူဆရပါ။')+
        table(['Dataset','GT observations gained','GT observations lost','Net FN change'],[[b,sum(r['gained_GT_observations'] for r in coverage if r['benchmark']==b),sum(r['lost_GT_observations'] for r in coverage if r['benchmark']==b),sum(r['net_FN_change'] for r in coverage if r['benchmark']==b)] for b in ('MOT17','MOT20')])+
        p('Gained/lost သည် တူညီသော frame + GT ID ကို run နှစ်ခုအကြား တိုက်စစ်ထားခြင်းဖြစ်သည်။ လူဘယ်နှယောက်ကို အပြီးကယ်နိုင်သည်ဟု မဖတ်ရပါ။'))
    section('၁၁။ ဘာကြောင့် မတိုးတက်သလဲ',p(f'Rule အသစ်သည် 0.10–<0.15 band ထဲက recent + ambiguous pair ကိုသာ ပြောင်းသည်။ Real-data replay တွင် local filtering opportunities သည် MOT17 {sum(r["benchmark"]=="MOT17" for r in filtered)} ကြိမ်နှင့် MOT20 {sum(r["benchmark"]=="MOT20" for r in filtered)} ကြိမ်သာ ရှိသည်။ ထို့ကြောင့် detector မှ box မရသော FN အများစု သို့မဟုတ် score ≥0.15 FP များကို မဖြေရှင်းနိုင်ပါ။')+
        p('IoU ပြိုင်ဘက်များနီးခြင်းသည် false positive ဟု တိုက်ရိုက်မဆိုလိုပါ။ လူများနီးကပ်ချိန်တွင် မှန်ကန်သော box လည်း ambiguous ဖြစ်နိုင်သည်။ Match တစ်ကြိမ်ပယ်သည့်အခါ နောက် frame ၏ Kalman prediction၊ active status နှင့် assignment လည်း ပြောင်းနိုင်သည်။ ထို့ကြောင့် ပယ်သည့် pair 12 ခုကို FP 12 ခု လျော့မည်ဟု မတွက်နိုင်ပါ။')+
        p('ဤအကြောင်းပြချက်သည် rule ၏ ကန့်သတ်ချက်နှင့် စမ်းသပ်ထားသော outcome များမှ ချိတ်ဆက်ရှင်းပြခြင်းဖြစ်သည်။ Real-data အမှားအားလုံးကို အကြောင်းရင်းတစ်ခုတည်းကြောင့်ဟု မသက်သေပြထားပါ။'))
    section('၁၂။ Professor ကို တင်ပြနိုင်သော ကောက်ချက်',note('“တူညီသော pretrained detector နှင့် ကိုယ်ပိုင် tracker ကို အသုံးပြု၍ fixed confidence floors 0.08 မှ 0.15 အထိ ၆ မျိုးနှင့် state-dependent policies ၂ မျိုးကို နှိုင်းယှဉ်ခဲ့ပါသည်။ Threshold နိမ့်ခြင်းက FN လျော့စေသော်လည်း FP နှင့် fragmentation တိုးနိုင်ပါသည်။ Track recency နှင့် matching ambiguity ကို သုံးထားသော rule အသစ်က dataset နှစ်ခုလုံးတွင် consistent improvement မပေးနိုင်ပါ။ ထို့ကြောင့် confidence threshold တစ်ခုတည်းဖြင့် FP၊ FN နှင့် identity continuity အားလုံးကို တစ်ပြိုင်နက် မဖြေရှင်းနိုင်ကြောင်း တွေ့ရပါသည်။”')+
        p('MOT17 combined IDF1/HOTA ရည်ရွယ်ချက်အတွက် စမ်းထားသော fixed settings ထဲတွင် 0.13 သည် အကောင်းဆုံး observation ဖြစ်သည်။ MOT20 တွင် 0.08 ဖြစ်သည်။ FP နည်းရန် ဦးစားပေးလျှင် နှစ်ခုလုံးတွင် 0.15 က fixed settings အတွင်း FP အနည်းဆုံးဖြစ်သည်။ ဤသည် dataset-specific tradeoff ဖြစ်ပြီး universal best threshold မဟုတ်ပါ။')+
        p('ဒီ rule အသစ်ကို default tracker အဖြစ် မပြောင်းထားပါ။ ဆရာ့ထံ result tables၊ scene-level evidence နှင့် negative finding ကို အရင်တင်ပြနိုင်ပါသည်။ အလိုအလျောက် threshold ၆ ခုထဲက ရွေးမည့် learned/adaptive policy အသစ်တည်ဆောက်လိုပါက ဦးစားပေး metric နှင့် မမြင်ဖူးသေးသော validation scenes ကို အရင်သတ်မှတ်ပြီး သီးခြားစမ်းသပ်ရပါမည်။'))
    section('၁၃။ ပြန်စမ်းနိုင်မှုနှင့် ကန့်သတ်ချက်',p('နည်းလမ်း ၈ ခု × scene ၁၁ ခု = prediction exports ၈၈ ခုကို archived audited outputs နှင့် byte-for-byte တူကြောင်း စစ်ထားသည်။ Shared 0.08 cache ၏ score ≥0.10 detections သည် မူလ cache နှင့် frame တိုင်း တူညီသည်။ Audited identity evaluator ရလဒ်ကိုသာ သုံးထားပြီး combined counts နှင့် IDF1 formula ကို ပြန်စစ်ထားသည်။')+
        p('ယခင် evaluator audit မတိုင်မီ ထုတ်ထားသော IDF1 တန်ဖိုးအချို့နှင့် ဤဇယား ကွာနိုင်သည်။ ဒီ report ထဲတွင် audited IDF1 ကိုသာ နှိုင်းယှဉ်ထားသည်။ IDF1/HOTA combined values ကို scene percentages ရိုးရိုးပျမ်းမျှယူ၍ မတွက်ထားပါ။')+
        p('MOT17 နှင့် MOT20 နှစ်ခုလုံးကို အရင်လေ့လာထားပြီးဖြစ်သဖြင့် unseen independent validation ဟု မခေါ်ပါ။ Statistical significance၊ best hyperparameter၊ detector အသစ်၏အကျိုး သို့မဟုတ် official ByteTrack performance ကို ဒီစမ်းသပ်မှုက မသက်သေပြပါ။ FPS benchmark လည်း မပါပါ။')+
        p('အဓိကဖိုင်များ: metrics.csv (104 rows)၊ combined_metrics.csv (16 rows)၊ deltas_vs_recency.csv၊ retrospective_best_fixed.csv၊ low_score_outcomes.csv၊ paired_GT_coverage.csv နှင့် checks.json။ မူလ detector/tracker source မပြောင်းထားပါ။'))
    css=''.join(fonts)+'''*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:#233348;font-family:Myanmar,Arial,sans-serif;font-size:15px;line-height:1.9}main{max-width:1200px;margin:36px auto;padding:0 24px}header{background:#17344d;color:white;border-radius:20px;padding:34px}h1{font-size:30px;line-height:1.7;margin:8px 0}h2{font-size:23px;color:#076b70;line-height:1.8}section{background:white;border:1px solid #dce4e9;border-radius:16px;padding:26px 30px;margin-top:22px}p{margin:15px 0}.note{background:#e8f5f2;border-left:5px solid #087e83;padding:18px 22px;border-radius:8px}.flow{text-align:center;padding:24px;background:#f1f5fa;border-radius:12px;line-height:2.3}.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:14px 0}th,td{padding:11px 10px;text-align:left;border-bottom:1px solid #dde5eb;vertical-align:top}th{background:#e8eff5;color:#213b51;white-space:nowrap}tr:nth-child(even){background:#f7fafc}td:first-child{font-weight:700}img{max-width:100%;display:block;border-radius:8px}details{margin:12px 0;border:1px solid #dce4e9;border-radius:8px;padding:12px}summary{cursor:pointer;font-weight:700;color:#076b70}footer{text-align:center;padding:24px;color:#5c6b7c;font-size:13px}@media(max-width:700px){main{padding:0 10px;margin:12px auto}section,header{padding:18px}h1{font-size:24px}h2{font-size:21px}}@media print{body{background:white}main{max-width:none;margin:0;padding:0}section{break-inside:auto;border:0;border-top:1px solid #ccc;border-radius:0}details{display:block}h2{break-after:avoid}.note,table,img{break-inside:avoid}}'''
    document='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Professor feedback — six thresholds and adaptive tracking</title><style>'+css+'</style><main><header><small>PROFESSOR FEEDBACK · CONTROLLED TRACKING STUDY · 23 NOV 2026</small><h1>Low-score boxes ကို ဘယ်လိုရွေးသုံးသင့်သလဲ</h1><div>Fixed threshold ၆ မျိုး + adaptive policies ၂ မျိုး<br>မူလ YOLOX-S detector + ကိုယ်ပိုင် tracker · မြန်မာရှင်းလင်းချက်</div></header>'+''.join(sections)+'<footer>Full scenes · same detections · offline GT evaluation · exploratory development results</footer></main></html>'
    (OUT/'report_burmese.html').write_text(document)
    checks=json.loads((OUT/'checks.json').read_text())
    checks.update(offline_CLEAR_counts_reproduced=True,paired_GT_FN_deltas_exact=True,analysis_source_sha256=m.study.sha256(Path(__file__)),report_html_created=True)
    m.study.save_json(OUT/'analysis_checks.json',checks)
    print('Saved Burmese report, scene comparisons and offline diagnostics.',flush=True)

if __name__=='__main__':main()

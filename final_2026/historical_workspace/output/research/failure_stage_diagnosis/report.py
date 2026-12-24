"""Validate the diagnostic partitions and produce an easy Burmese report."""
from collections import Counter,defaultdict
import base64
import csv
import html
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
FLOORS=[.08,.10,.12,.125,.13,.15]
LABELS={
 'no_cached_box_iou05_at_008':'0.08 cache မှာ IoU 0.5 ပြည့်သော box မရှိ',
 'support_only_below_score_floor':'Box ရှိသော်လည်း score threshold အောက်သာရှိ',
 'support_exported_but_clear_unmatched':'Box ကို export လုပ်ပြီးသော်လည်း CLEAR တွင် ဤ GT နှင့် မချိတ်နိုင်',
 'support_exported_but_removed_in_preprocessing':'Supporting outputs အားလုံး evaluation preprocessing တွင် ဖယ်ရှားခံရ',
 'unused_high_box_birth_confirmation_wait':'High box ရှိသော်လည်း track အသစ် အတည်ပြုရန် စောင့်နေ',
 'unused_low_has_active_edge_assignment_competition':'Low box အတွက် active matching edge ရှိသော်လည်း အခြား assignment ကို ရွေးသွား',
 'unused_low_prior_gt_track_lost_iou_eligible':'ယခင် GT track က lost ဖြစ်ပြီး low matching မပါဝင်နိုင်',
 'unused_low_overlaps_unconfirmed_track':'Low box သည် tentative track နှင့် overlap ရှိသော်လည်း confirm မလုပ်နိုင်',
 'unused_low_active_pool_but_no_iou_edge':'Active tracks ရှိသော်လည်း supporting low box နှင့် IoU edge မရှိ',
 'unused_low_no_active_confirmed_track':'Supporting low box ရှိသော်လည်း active confirmed track မရှိ',
}

def read(name):return list(csv.DictReader((OUT/name).open()))
def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def main():
    rows=read('combined_summary.csv')
    assert len(rows)==12
    for r in rows:
        for k,v in r.items():
            if k not in ('benchmark','sequence','variant','threshold'):r[k]=int(v)
        r['threshold']=float(r['threshold'])
    rows.sort(key=lambda r:(r['benchmark'],r['threshold']))
    partitions=[];detail=[];parts={};text=[
        'FN/FP အကြောင်းရင်း ခွဲတွက်ခြင်း — လွယ်ကူသော မြန်မာဘာသာ report',
        'မေးခွန်း: Dataset အလိုက် threshold မတူရခြင်းမှာ detection၊ matching၊ tracking rules တို့မှ ဘယ်အပိုင်းနှင့် ပိုဆိုင်သလဲ?',
        'MOT17 scene ၇ ခုနှင့် MOT20 scene ၄ ခု၊ threshold ၆ ခုလုံးကို စစ်ထားသည်။ Detector inference ပြန်မလုပ်ဘဲ shared .08 cache ကို သုံးသည်။',
        'Actual FN/FP သည် မူလ TrackEval pedestrian preprocessing နှင့် CLEAR matching အတိုင်း ဖြစ်သည်။ Tracker ကို GT မပေးပါ။ GT ကို offline ရှင်းလင်းချက်အတွက်သာ သုံးသည်။',
        'Raw tracker outputs ၆၆ scene/method combinations နှင့် FP/FN/IDSW/Frag တို့ မူလရလဒ်နှင့် တူကြောင်း စစ်သည်။',
        'အဓိက FN အုပ်စု ၃ ခု',
        'A. .08 cache တွင်တောင် GT နှင့် IoU .5 ပြည့်သော box မရှိ။',
        'B. Box ရှိသော်လည်း လက်ရှိ threshold အောက်တွင်သာရှိ။',
        'C. Threshold ပြည့်သော supporting box ရှိသော်လည်း actual output က ဤ GT ကို မချိတ်နိုင်။',
        'A+B+C = actual FN အတိအကျ ဖြစ်သည်။ C တွင် matching၊ lifecycle၊ one-box/multiple-person ambiguity နှင့် evaluation assignment/preprocessing တို့ ပါနိုင်သည်။','']
    for r in rows:
        a=r['no_cached_box_iou05_at_008'];b=r['support_only_below_score_floor'];d=r['FN']-a-b
        assert a==r['evaluated_gt']-r['cache008_any_box_support']
        assert b==r['cache008_any_box_support']-r['threshold_any_box_support']
        assert d==sum(r[k] for k in LABELS if k not in ('no_cached_box_iou05_at_008','support_only_below_score_floor'))
        capacity=r['optimistic_one_to_one_capacity']
        shared=r['threshold_any_box_support']-capacity
        online=capacity-r['TP']
        assert min(a,b,d,shared,online)>=0 and a+b+shared+online==r['FN']
        p=dict(benchmark=r['benchmark'],variant=r['variant'],threshold=r['threshold'],evaluated_gt=r['evaluated_gt'],TP=r['TP'],FN=r['FN'],FP=r['FP'],IDSW=r['IDSW'],Frag=r['Frag'],
            A_no_cached_support_at_008=a,A_pct_of_FN=100*a/r['FN'],B_only_below_floor=b,B_pct_of_FN=100*b/r['FN'],
            C_support_available_but_missed=d,C_pct_of_FN=100*d/r['FN'],
            optimistic_shared_box_capacity_shortfall=shared,optimistic_online_capacity_gap=online,
            optimistic_capacity=capacity,optimistic_capacity_pct_of_GT=100*capacity/r['evaluated_gt'],actual_tracking_recall_pct=100*r['TP']/r['evaluated_gt'])
        partitions.append(p);parts[r['benchmark'],r['variant']]=p
        for k in LABELS:
            detail.append(dict(benchmark=r['benchmark'],variant=r['variant'],threshold=r['threshold'],reason=k,reason_burmese=LABELS[k],count=r[k],pct_of_FN=100*r[k]/r['FN']))
    write('stage_decomposition.csv',partitions)
    write('combined_fn_reasons.csv',detail)
    transitions=defaultdict(Counter)
    for r in read('transitions_vs_010.csv'):
        transitions[r['benchmark'],r['variant']][r['baseline_reason'],r['new_reason']]+=int(r['count'])
    transition_summary=[]
    for (benchmark,name),counts in transitions.items():
        gained=sum(n for (a,b),n in counts.items() if a!='matched' and b=='matched')
        lost=sum(n for (a,b),n in counts.items() if a=='matched' and b!='matched')
        base=parts[benchmark,'fixed010'];new=parts[benchmark,name]
        assert lost-gained==new['FN']-base['FN']
        direct=counts['support_only_below_score_floor','matched']
        transition_summary.append(dict(benchmark=benchmark,variant=name,threshold=new['threshold'],
            recovered_GT_observations=gained,newly_missed_GT_observations=lost,net_FN_change=lost-gained,
            recovered_from_baseline_below_floor=direct,
            recovered_from_other_baseline_FN_reasons=gained-direct))
    write('threshold_transition_summary.csv',transition_summary)
    bands=read('combined_score_band_outcomes.csv')
    prior_rows=read('combined_prior_track_status.csv')
    prior_labels={
        'never_CLEAR_matched_to_this_GT':'ဤ GT လူနှင့် ယခင် CLEAR match တစ်ကြိမ်မှ မရှိသေး',
        'prior_track_expired':'ယခင် GT နှင့် ချိတ်ဖူးသော track သည် buffer ကျော်ပြီး expire ဖြစ်',
        'prior_track_retained_but_lost':'ယခင် track သိမ်းထားသေးသော်လည်း lost ဖြစ်နေ',
        'prior_track_active_but_unmatched':'ယခင် track အရင် frame တွင် active ဖြစ်ပြီး ယခု မချိတ်နိုင်',
        'prior_track_exported_this_frame_high':'ယခင် track က ယခု high box တစ်ခုနှင့် output ထွက်နေ',
        'prior_track_exported_this_frame_low':'ယခင် track က ယခု low box တစ်ခုနှင့် output ထွက်နေ',
    }
    weak=[]
    for benchmark in ('MOT17','MOT20'):
        values={r['outcome']:int(r['count']) for r in bands if r['benchmark']==benchmark and r['variant']=='fixed008' and r['score_band']=='008_to_010'}
        tp=values.get('TP',0);fp=values.get('FP',0)
        weak.append(dict(benchmark=benchmark,score_band='0.08 <= score < 0.10',TP=tp,FP=fp,removed_in_preprocessing=values.get('removed_in_preprocessing',0),
            clear_precision_pct=100*tp/(tp+fp) if tp+fp else 0))
    write('new_weak_band_outcomes.csv',weak)
    sections=[]
    for benchmark in ('MOT17','MOT20'):
        group=[r for r in partitions if r['benchmark']==benchmark]
        assert [r['threshold'] for r in group]==FLOORS
        assert len({r['A_no_cached_support_at_008'] for r in group})==1
        base=parts[benchmark,'fixed010'];new=parts[benchmark,'fixed008']
        text.extend([benchmark,'Threshold | FN | A: cache box မရှိ | B: score ပယ် | C: box ရှိသော်လည်း လွတ်'])
        vals=[]
        for r in group:
            text.append(f"{r['threshold']:g} | {r['FN']:,} | {r['A_no_cached_support_at_008']:,} ({r['A_pct_of_FN']:.2f}%) | {r['B_only_below_floor']:,} ({r['B_pct_of_FN']:.2f}%) | {r['C_support_available_but_missed']:,} ({r['C_pct_of_FN']:.2f}%)")
            vals.append([f"{r['threshold']:g}",f"{r['FN']:,}",f"{r['A_no_cached_support_at_008']:,} ({r['A_pct_of_FN']:.1f}%)",f"{r['B_only_below_floor']:,} ({r['B_pct_of_FN']:.1f}%)",f"{r['C_support_available_but_missed']:,} ({r['C_pct_of_FN']:.1f}%)"])
        chosen=next(r for r in rows if r['benchmark']==benchmark and r['variant']=='fixed010')
        details=sorted([(k,chosen[k]) for k in LABELS if k not in ('no_cached_box_iou05_at_008','support_only_below_score_floor')],key=lambda kv:-kv[1])
        text.append('Threshold 0.10 အတွက် C အုပ်စု အသေးစိတ်:')
        for k,v in details:text.append(f'{LABELS[k]}: {v:,}')
        prior=sorted([r for r in prior_rows if r['benchmark']==benchmark and r['variant']=='fixed010' and r['reason']=='unused_low_active_pool_but_no_iou_edge'],key=lambda r:-int(r['count']))
        assert sum(int(r['count']) for r in prior)==chosen['unused_low_active_pool_but_no_iou_edge']
        text.append('Active tracks ရှိသော်လည်း low box နှင့် IoU edge မရှိသောအုပ်စုကို ယခင် GT association အလိုက် ထပ်ခွဲခြင်း:')
        for r in prior:text.append(f"{prior_labels[r['prior_track_status']]}: {int(r['count']):,}")
        text.append('Active pool ရှိသည်ဆိုခြင်းက ဤလူ၏ track active ဖြစ်နေသည်ဟု မဆိုလိုပါ။ အခြားလူ၏ tracks များ ရှိနေနိုင်သည်။ Never CLEAR matched ဆိုခြင်းက internal tentative track လုံးဝမရှိဟု မဆိုလိုပါ။')
        tr=next(r for r in transition_summary if r['benchmark']==benchmark and r['variant']=='fixed008')
        text.extend(['0.10 → 0.08: actual GT observation ပြောင်းလဲမှု',
            f"ယခင်လွတ်ပြီး ယခုပြန်ချိတ်နိုင်: {tr['recovered_GT_observations']:,}",
            f"ယခင်ချိတ်နိုင်ပြီး ယခုလွတ်: {tr['newly_missed_GT_observations']:,}",
            f"အသားတင် FN ပြောင်းလဲမှု: {tr['net_FN_change']:+,}",
            f"ပြန်ချိတ်နိုင်မှုများထဲတွင် ယခင် score threshold အောက်ဖြစ်ခဲ့သော GT observations: {tr['recovered_from_baseline_below_floor']:,}"])
        w=next(r for r in weak if r['benchmark']==benchmark)
        text.extend([f"0.08–0.10 band tracking outputs: TP {w['TP']:,}, FP {w['FP']:,}, evaluated precision {w['clear_precision_pct']:.2f}%, preprocessing ဖယ် {w['removed_in_preprocessing']:,}",
            'ဒီ precision သည် export လုပ်ပြီးသား tracking outputs အတွက်သာဖြစ်သည်။ Raw detection precision မဟုတ်ပါ။ FN အားလုံးအတွက် recall ကိုလည်း မပြောပါ။',
            f"0.08 ကြောင့် net TP တိုး {base['FN']-new['FN']:,} ခုထဲတွင် score 0.08–0.10 output TP {w['TP']:,} ခုပါသည်။ Score 0.10 အထက် outputs ၏ net TP ပြောင်းလဲမှုက {base['FN']-new['FN']-w['TP']:+,} ဖြစ်သည်။ Threshold ပြောင်းခြင်းက အခြား boxes/frames များ၏ matching ကိုပါ ပြောင်းစေနိုင်သည်။ ဘယ် mechanism ကြောင့်ဟု သီးသန့်ခွဲထားခြင်း မဟုတ်ပါ။",
            f"0.10 optimistic geometric one-to-one capacity: {base['optimistic_capacity']:,} ({base['optimistic_capacity_pct_of_GT']:.2f}% of GT); actual tracking recall {base['actual_tracking_recall_pct']:.2f}%",''])
        sections.append(f'<section><h2>{benchmark}: FN ဘယ်အဆင့်မှာ လွတ်သလဲ?</h2>'+table(['Threshold','FN စုစုပေါင်း','A: .08 cache box မရှိ','B: score ပယ်','C: box ရှိသော်လည်း လွတ်'],vals)
            +'<h3>0.10 မှာ box ရှိသော်လည်း လွတ်သော အုပ်စု</h3>'+table(['စစ်တွေ့သော အခြေအနေ','FN observations'],[[LABELS[k],f'{v:,}'] for k,v in details])
            +'<h3>IoU edge မရှိသော အုပ်စုထဲက ယခင် track အခြေအနေ</h3>'+table(['ယခင် GT association အရ စစ်တွေ့သောအခြေအနေ','FN observations'],[[prior_labels[r['prior_track_status']],f"{int(r['count']):,}"] for r in prior])
            +'<p>အခြားလူ၏ active tracks ရှိခြင်းနှင့် ဤလူ၏ track active ဖြစ်ခြင်း မတူပါ။ ယခင် CLEAR match မရှိခြင်းသည် internal tentative track လုံးဝမရှိကြောင်း မသက်သေပြပါ။</p>'
            +f'<div class="note"><b>0.10 → 0.08:</b> ယခင်လွတ်ပြီး ပြန်ချိတ်နိုင် {tr["recovered_GT_observations"]:,} ခု၊ ယခင်ချိတ်နိုင်ပြီး အသစ်လွတ် {tr["newly_missed_GT_observations"]:,} ခု။ အသားတင် FN {tr["net_FN_change"]:+,} ဖြစ်ပါတယ်။</div>'
            +f'<p>Score 0.08–0.10 tracking outputs ထဲမှာ TP {w["TP"]:,}၊ FP {w["FP"]:,} ရှိပြီး evaluated precision က {w["clear_precision_pct"]:.2f}% ပါ။ ဒါက raw detector precision မဟုတ်ပါ။</p></section>')
    text+=['အဓိပ္ပာယ်ကို မလွဲရန်',
        'FN observations ဆိုသည်မှာ လူတစ်ယောက် frame တစ်ခုတွင် လွတ်ခြင်းဖြစ်သည်။ လူတစ်ယောက် frame 100 လွတ်လျှင် FN observations 100 ဖြစ်နိုင်သည်။ Unique လူအရေအတွက် မဟုတ်ပါ။',
        'Cache box မရှိခြင်းကို YOLO က လူကို လုံးဝမမြင်ခြင်းဟု မဆိုပါ။ Box score .08 အောက်၊ person class မရွေးခံရ၊ NMS ဖယ်ခံရ၊ box မတိကျခြင်းတို့လည်း ပါနိုင်သည်။ Cache တစ်ခုတည်းနှင့် ထိုအကြောင်းရင်းများ မခွဲနိုင်ပါ။',
        'IoU .5 ပြည့်သော box တစ်ခုသည် အနီးက လူနှစ်ယောက်လုံးနှင့် overlap ရှိနိုင်သည်။ Box support ရှိခြင်းသည် မှန်ကန်သော physical ID နှင့်ချိတ်နိုင်ကြောင်း သက်သေမဟုတ်ပါ။',
        'Optimistic capacity သည် GT ကိုသုံးပြီး frame တစ်ခုချင်း အများဆုံး one-to-one matching လုပ်သည့် ရည်ညွှန်းကိန်းဖြစ်သည်။ Online tracker အမှန်တကယ်ရနိုင်မည့် score သို့မဟုတ် detector precision မဟုတ်ပါ။',
        'FN hierarchy က အခြေအနေများ ထပ်နေပါက သတ်မှတ်ထားသော order ဖြင့် label တစ်ခုသာ ပေးသည်။ Unique causal attribution မဟုတ်ပါ။',
        'Active tracks ရှိပြီး IoU edge မရှိခြင်းသည် Kalman prediction မှားကြောင်းတစ်ခုတည်းကို မသက်သေပြပါ။ သက်ဆိုင်ရာလူ၏ active track မရှိခြင်း၊ box localization နှင့် camera motion တို့ပါ ဆိုင်နိုင်သည်။',
        'Lost/tentative restrictions ကို ဖြေလျှော့လျှင် FP/IDSW တိုးနိုင်သဖြင့် label အရေအတွက်ကို guaranteed recoverable FN ဟု မယူဆရပါ။',
        'Result များသည် ကြည့်ပြီးသား development data ဖြစ်သည်။ Statistical significance နှင့် independent validation မရှိပါ။']
    (OUT/'report_burmese.txt').write_text('\n'.join(text)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),constrained_layout=True)
    keys=['A_pct_of_FN','B_pct_of_FN','C_pct_of_FN'];colors=['#b64f68','#e7aa49','#197d88']
    labels=['No cached box IoU >= 0.5 at floor 0.08','Only boxes below current score floor','Supporting box exists; GT still unmatched']
    for ax,benchmark in zip(axes,('MOT17','MOT20')):
        group=[r for r in partitions if r['benchmark']==benchmark];bottom=np.zeros(6)
        for k,color,label in zip(keys,colors,labels):
            values=np.array([r[k] for r in group]);ax.bar(range(6),values,bottom=bottom,color=color,label=label)
            for i,v in enumerate(values):
                if v>=7:ax.text(i,bottom[i]+v/2,f'{v:.1f}%',ha='center',va='center',color='white',fontweight='bold',fontsize=9)
            bottom+=values
        ax.set_xticks(range(6),[f'{v:g}' for v in FLOORS]);ax.set_ylim(0,106)
        ax.set_xlabel('Low-score floor');ax.set_ylabel('Share of actual CLEAR FN (%)');ax.set_title(benchmark)
    fig.suptitle('Where missed GT observations lack support | All 11 scenes, six floors\nGeometric diagnostic partition; not unique causal attribution',fontsize=14)
    handles,leg=axes[0].get_legend_handles_labels();fig.legend(handles,leg,loc='outside lower center',ncol=1,frameon=False)
    fig.savefig(OUT/'fn_stage_partition.png',dpi=180);plt.close(fig)
    fonts=[]
    for index,weight in ((6,'400'),(1,'700')):
        f=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=index);buf=io.BytesIO();f.save(buf)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(buf.getvalue()).decode()});font-weight:{weight};}}')
    chart=base64.b64encode((OUT/'fn_stage_partition.png').read_bytes()).decode()
    header='<h1>Detection လား? Matching လား? Tracking rules လား?</h1><div class="note">အောက်က အရေအတွက်များက <b>လူတစ်ယောက် frame တစ်ခုတွင် လွတ်သွားခြင်း</b> ကို ရေတွက်တာပါ။ လူအရေအတွက် သီးသန့် မဟုတ်ပါ။ A + B + C က actual FN နဲ့ အတိအကျတူပါတယ်။</div><p><b>A:</b> .08 cache မှာ IoU .5 ပြည့်သော box မရှိ။ <b>B:</b> box ရှိသော်လည်း threshold အောက်ဖြစ်နေ။ <b>C:</b> threshold ပြည့်သော box ရှိသော်လည်း matching/lifecycle/ambiguity ကြောင့် output အဖြစ် GT နဲ့ မချိတ်နိုင်။</p>'
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FN/FP အကြောင်းရင်း ခွဲတွက်ခြင်း</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;line-height:2;background:#eef3f5;color:#173743;margin:0}main{max-width:1140px;margin:28px auto;padding:32px;background:white;border-radius:20px}h1,h2,h3{color:#176978}.note{padding:18px;background:#e7f5f0;border-left:5px solid #137d89;margin:20px 0}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:11px 9px;border-bottom:1px solid #d4e2e7;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#205e6b;color:white}tr:nth-child(even){background:#f5f9fa}section{margin:32px 0}img{max-width:100%;height:auto}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}@media(max-width:650px){main{margin:0;padding:16px}h1{font-size:24px}}
</style><main>'''+header+f'<img alt="FN diagnostic partition" src="data:image/png;base64,{chart}">'+''.join(sections)+'<h2>အသေးစိတ်နှင့် ကန့်သတ်ချက်များ</h2><pre>'+html.escape('\n'.join(text))+'</pre></main></html>'
    (OUT/'report_burmese.html').write_text(doc)
    checks=json.loads((OUT/'checks.json').read_text())
    checks.update(stage_A_B_equal_coverage_deficits=True,stage_partition_sums_exact=True,capacity_partition_sums_exact=True,
        transition_net_changes_match_FN=True,cache_absence_count_constant_across_floors=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('\n'.join(text))

if __name__=='__main__':main()

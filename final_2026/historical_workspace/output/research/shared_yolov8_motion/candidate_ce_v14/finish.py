"""Compare original/controlled decoders honestly; preserve both measured results."""
from pathlib import Path
import csv,json,statistics as st,hashlib,importlib.util
import numpy as np,cv2
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OTHER=HERE/'results_decoder_control'
def read(p):return list(csv.DictReader(p.open()))
def main():
    spec=importlib.util.spec_from_file_location('ce_local_report',HERE/'report.py');rep=importlib.util.module_from_spec(spec);spec.loader.exec_module(rep)
    summaries=[];fields=['Frag','FN','FP','IDSW','IDF1','HOTA']
    for decoder,root in [('Initial',OUT),('Controlled',OTHER)]:
        rows=read(root/'tracking/evaluation/combined_metrics.csv')
        for method in ['baseline','untrained','BCE','CE']:
            rr=[r for r in rows if r['variant']==method or r['variant'].startswith(method+'_s')]
            summaries.append(dict(decoder=decoder,model=method,**{k:st.mean(float(r[k]) for r in rr) for k in fields}))
    fig,axes=rep.plt.subplots(1,3,figsize=(13,4.5));labels=['Base','Untrained','BCE','CE'];colors=['#8b99ad','#c0ccd3','#dba052','#12838a']
    controlled=[r for r in summaries if r['decoder']=='Controlled']
    for ax,k in zip(axes,['Frag','IDSW','HOTA']):
        vv=[r[k] for r in controlled];bars=ax.bar(labels,vv,color=colors)
        for bar,v in zip(bars,vv):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{v:.2f}' if k=='HOTA' else f'{v:.1f}',ha='center',va='bottom')
        ax.set_title(k+(' (higher better)' if k=='HOTA' else ' (lower better)'));ax.set_ylim(0,max(vv)*1.23+1);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Controlled decoder | unchanged trained heads | evaluation',fontsize=15);fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'decoder_comparison.png',dpi=180);rep.plt.close(fig)
    with (OUT/'decoder_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    for phase in ['validation','evaluation']:
        check=json.loads((OTHER/'tracking'/phase/'decoder_control_checks.json').read_text());assert check['untrained_exact_baseline_full_exports']
        check=json.loads((OTHER/'tracking'/phase/'checks.json').read_text());assert check['all_matching_checkpoint_hashes_preserved']
    base=next(r for r in controlled if r['model']=='baseline');ce=next(r for r in controlled if r['model']=='CE')
    dominates=ce['Frag']<base['Frag'] and ce['FN']<=base['FN'] and ce['IDF1']>=base['IDF1'] and ce['HOTA']>=base['HOTA'] and ce['IDSW']<=base['IDSW']
    verdict='ဒီ control အတွင်း CE က စစ်ထားတဲ့ metric အားလုံးအတွက် baseline ထက် ကောင်းလာပါတယ်။' if dominates else 'ဒီစမ်းသပ်မှုအရ Cross-Entropy head ကို baseline အစား ချက်ချင်းမသုံးသင့်သေးပါ။ Loss ကျလာပေမယ့် fragmentation နဲ့ ID continuity ကို တစ်ပြိုင်နက် ပိုကောင်းစေကြောင်း မပြနိုင်သေးပါ။'
    section='<section><h2>နောက်ဆုံးအဖြေ — decoder ကိုလည်း သီးခြားစစ်ခြင်း</h2><p><b>'+verdict+'</b></p><p>ပထမ decoder မှာ မလေ့ကျင့်ရသေးတဲ့ head ထည့်ရုံနဲ့ IDSW 20 → 100 ဖြစ်သွားပါတယ်။ ဒါကြောင့် NN training အကျိုးနဲ့ assignment objective ပြောင်းခြင်းရဲ့ အကျိုးကို ရောမယူနိုင်ပါ။ ပထမ decoder က learned rows ရဲ့ raw logit margin နဲ့ အခြား rows ရဲ့ cardinality-bonus cost ကို ရောသုံးထားပါတယ်။ Scale မတူမှုနဲ့ priority ပြောင်းမှုက ဖြစ်နိုင်တဲ့အကြောင်းရင်းပါ။ အဲဒီတစ်ချက်တည်းကြောင့် အားလုံးဖြစ်တယ်လို့ မသက်သေပြသေးပါ။</p><p>ထပ်စမ်းတဲ့ control က <code>score = old_score + 0.1 × [sigmoid(candidate − noMatch) − sigmoid(frozen_base)]</code> ကို သုံးပြီး အရင် cardinality priority နဲ့ IoU gate ကို ထားပါတယ်။ Neural no-match veto ကိုလည်း ထားပါတယ်။ Parameter 0.1 ကို မရွေးချယ်မီ fixed သတ်မှတ်ပြီး sweep မလုပ်ပါ။ မလေ့ကျင့်ရသေးတဲ့ head ရဲ့ output တွေက baseline နဲ့ frame အားလုံးအတွက် အတိအကျပြန်တူကြောင်း စစ်ထားပါတယ်။</p><p class="note">ဒီ control ကို ပထမ evaluation ရလဒ်ကို တွေ့ပြီးမှ ထပ်စမ်းထားတာဖြစ်လို့ development follow-up ပါ။ Train လုပ်ပြီးသား head checkpoint ခြောက်ခုကို မပြောင်းဘဲ ပြန်သုံးပါတယ်။ Evaluation နဲ့ epoch/seed မရွေးပါ။</p><img src="decoder_comparison.png">'+rep.table(summaries,['decoder','model']+fields)+'<p><a href="decoder_comparison.csv">Decoder comparison CSV</a> · <a href="../results_decoder_control/decoder_plan.json">Control plan</a> · <a href="../results_decoder_control/tracking/evaluation/combined_metrics.csv">All controlled tracking results</a></p></section>'
    path=OUT/'report_my.html';h=path.read_text();anchor='<section><h2>၁။ ဘာကို တကယ် train လုပ်ခဲ့သလဲ?</h2>';assert anchor in h;h=h.replace(anchor,section+anchor);path.write_text(h)
    summary=dict(initial_and_controlled_means=summaries,CE_dominates_baseline_under_control=dominates,heads_retrained_for_control=False,test_seed_selection=False,development_only=True)
    (OUT/'final_summary.json').write_text(json.dumps(summary,indent=2));checks=json.loads((OUT/'verification.json').read_text());checks['controlled_untrained_full_exports_exact_baseline_both_phases']=True
    video=OUT/'CE_control_30frames.txt'
    if video.exists():
        actual=np.loadtxt(video,delimiter=',').reshape(-1,10);expected=np.loadtxt(OTHER/'tracking/evaluation/MOT17/trackers/CE_s20261201/data/MOT17-02-FRCNN.txt',delimiter=',').reshape(-1,10);np.testing.assert_array_equal(actual,expected[expected[:,0]<=30])
        cap=cv2.VideoCapture(str(video.with_suffix('.mp4')));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==30 and cap.read()[0];cap.release();checks['standalone_runner_exact_30frames']=True
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(summary,indent=2));print('DECODER CONTROL FINAL CHECKS PASS')
if __name__=='__main__':main()

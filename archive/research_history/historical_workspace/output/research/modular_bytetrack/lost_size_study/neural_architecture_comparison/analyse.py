"""Four-neural-model comparison: every seed, cutoff, curve and limitation."""
import base64,json,os
from collections import Counter
import numpy as np
import torch
import common as a
from networks import KINDS,create_model
os.environ.setdefault('MPLCONFIGDIR',str(a.PROJECT/'ambiguity_recovery/results/every_frame_audit/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def table(headers,rows):
    import html
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
def embed(p):return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()


def main():
    plan=a.verify();metrics=a.read(a.OUT/'combined_metrics.csv');fits=a.read(a.OUT/'training_summary.csv')
    assert len(fits)==84 and len(metrics)==26
    baseline=next(q for q in metrics if q['variant']=='F1_reference')
    summary=[]
    for kind in KINDS:
        for mode in ['fixed050','validation']:
            rr=[q for q in metrics if q['variant'].startswith(kind.upper()+'_s') and q['variant'].endswith('_'+mode)]
            assert len(rr)==3
            row=dict(model=kind,cutoff_policy=mode,seeds=3,parameters=sum(p.numel() for p in create_model(kind).parameters()))
            for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
                values=np.array([float(q[key]) for q in rr]);row[key+'_mean']=float(values.mean())
                row[key+'_sd']=float(values.std(ddof=1));row[key+'_min']=float(values.min());row[key+'_max']=float(values.max())
            row['seeds_above_F1_both_primary']=sum(float(q['IDF1'])>float(baseline['IDF1']) and float(q['HOTA'])>float(baseline['HOTA']) for q in rr)
            summary.append(row)
    a.write(a.OUT/'architecture_summary.csv',summary)
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),layout='constrained')
    for ax,key in zip(axes,['IDF1','HOTA','IDSW']):
        xx=np.arange(4)
        for offset,mode,color,label in [(-.18,'fixed050','#cf9a72','Fixed cutoff .50'),(.18,'validation','#8074b1','Inner-validation cutoff')]:
            rr=[next(q for q in summary if q['model']==k and q['cutoff_policy']==mode) for k in KINDS]
            ax.bar(xx+offset,[q[key+'_mean'] for q in rr],.36,yerr=[q[key+'_sd'] for q in rr],capsize=4,color=color,label=label)
        ax.axhline(float(baseline[key]),color='#426c7d',ls='--',label='F1 baseline')
        ax.set_xticks(xx,[k.upper() for k in KINDS]);ax.set_ylim(bottom=0)
        ax.set_title(key+(' ↑' if key in ['IDF1','HOTA'] else ' ↓'))
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=7,loc='lower left')
    fig.suptitle('MLP / GRU / LSTM / small causal temporal CNN\nMeans over 3 seeds; error bars = sample SD, NOT confidence intervals',fontsize=14)
    fig.savefig(a.OUT/'architecture_comparison.png',dpi=155);plt.close(fig)
    curves=a.read(a.OUT/'training_curves.csv');fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    first=plan['folds'][0]['test'];seed=a.SEEDS[0]
    for kind in KINDS:
        rr=[q for q in curves if q['test_scene']==first and int(q['seed'])==seed and q['model']==kind]
        ax.plot([int(q['epoch']) for q in rr],[float(q['validation_BCE']) for q in rr],label=kind.upper())
    ax.set(xlabel='Epoch',ylabel='Unweighted inner-validation BCE',title='First prespecified fold and seed; no best-run selection')
    ax.legend();ax.spines[['top','right']].set_visible(False);fig.savefig(a.OUT/'validation_curves.png',dpi=150);plt.close(fig)
    table_summary=table(['Architecture / policy','Parameters','IDF1 mean ± SD','HOTA mean ± SD','IDSW mean [range]','FP mean','FN mean','Seeds above F1 on both'],[[q['model'].upper()+' / '+q['cutoff_policy'],q['parameters'],f"{q['IDF1_mean']:.3f} ± {q['IDF1_sd']:.3f}",f"{q['HOTA_mean']:.3f} ± {q['HOTA_sd']:.3f}",f"{q['IDSW_mean']:.2f} [{q['IDSW_min']:.0f}–{q['IDSW_max']:.0f}]",f"{q['FP_mean']:.1f}",f"{q['FN_mean']:.1f}",str(q['seeds_above_F1_both_primary'])+' / 3'] for q in summary])
    full_table=table(['Variant','IDF1 ↑','HOTA ↑','IDSW ↓','FP ↓','FN ↓','Frag ↓'],[[q['variant'],f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",q['IDSW'],q['FP'],q['FN'],q['Frag']] for q in metrics])
    folds_table=table(['Test scene','Inner validation (2)','Training (4)'],[[q['test'],', '.join(q['validation']),', '.join(q['training'])] for q in plan['folds']])
    models_table=table(['Model','History encoder','Pair/head','Trainable parameters'],[
        ['MLP','5×6 history ကို flatten + mask','51→32→16→1',2209],
        ['GRU','6D observations → GRU hidden16','16 pair +16 hidden →16→1',1697],
        ['LSTM','6D observations → LSTM hidden16','16 pair +16 hidden →16→1',2081],
        ['TCN-style','causal Conv1d 6→16→16, k3,d1/d2','16 pair +16 last valid →16→1',1633]])
    inventory=a.read(a.OUT/'replay_inventory.csv');gate_counts=[]
    for kind in KINDS:
        for mode in ['fixed050','validation']:
            rr=[q for q in inventory if q['variant'].startswith(kind.upper()+'_s') and q['variant'].endswith('_'+mode)]
            total=sum(int(q.get('candidates') or 0) for q in rr);rejected=sum(int(q.get('rejected') or 0) for q in rr)
            gate_counts.append(dict(model=kind,policy=mode,all3_seed_candidate_edges=total,rejected=rejected,rejection_pct=100*rejected/total if total else 0))
    a.write(a.OUT/'gate_rejections_summary.csv',gate_counts)
    gate_table=table(['Model / policy','Candidate edges over all3 seeds','Rejected','Rejected %'],[[q['model'].upper()+' / '+q['policy'],q['all3_seed_candidate_edges'],q['rejected'],f"{q['rejection_pct']:.1f}"] for q in gate_counts])
    positive=[q for q in summary if q['seeds_above_F1_both_primary']==3]
    if positive:
        finding='ဒီ setting တွင် seed 3 မျိုးလုံး F1 ၏ IDF1/HOTA နှစ်ခုလုံးကို ကျော်သော rows ရှိပါတယ်: '+', '.join(q['model'].upper()+' / '+q['cutoff_policy'] for q in positive)+'. သို့သော် test results ကြည့်ပြီး winner ရွေးကာ generalization ဟု မဆိုပါ။'
    elif any(q['seeds_above_F1_both_primary']>0 for q in summary):
        finding='အချို့ model/seed rows သည် F1 ထက် ကောင်းသော်လည်း seeds 3 မျိုးလုံးအတွက် primary metrics နှစ်ခုလုံး တည်ငြိမ်စွာ မကျော်နိုင်သေးပါ။'
    else:
        finding='ဒီ protocol မှာ neural model မည်သည့် seed row မဆို F1 ၏ IDF1/HOTA နှစ်ခုလုံးကို မကျော်နိုင်သေးပါ။ Architecture ပိုပြောင်းရုံဖြင့် tracking improvement မအာမခံပါ။'
    smallest=min(int(q['train_pairs']) for q in fits);largest=max(int(q['train_pairs']) for q in fits)
    epochs=Counter(q['model'] for q in fits if int(q['epochs_run'])<150)
    training_table=table(['Model','Checkpoints','Train pairs per model','Early-stopped before150','Parameters'],[[k.upper(),21,f'{smallest}–{largest}',epochs[k],sum(p.numel() for p in create_model(k).parameters())] for k in KINDS])
    report=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MLP GRU LSTM TCN — trained tracking comparison</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1220px;margin:auto;padding:30px;line-height:1.95;font-size:15px;color:#1c3043;background:#fafbfd}}h1,h2{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:34px}}table{{border-collapse:collapse;background:white;width:100%;font-size:12px;line-height:1.65}}th,td{{padding:9px;border:1px solid #d6e0e8;text-align:left}}th{{background:#eaf1f7}}.scroll{{overflow-x:auto}}img{{max-width:100%;height:auto}}pre{{line-height:1.6;background:#eaf1f7;padding:18px;overflow:auto}}.muted{{color:#536a7d}}li{{margin-bottom:8px}}a{{color:#17668c}}</style>
<h1>MLP၊ GRU၊ LSTM၊ temporal CNN ကို တကယ် train / test လုပ်ထားသော နှိုင်းယှဉ်ချက်</h1>
<p class="muted">29 November 2026 · 4 architectures ×7 scene folds ×3 seeds =84 trained checkpoints · same YOLOv8n + own F1</p>
<h2>၁။ အဓိကရလဒ်</h2><p><strong>{finding}</strong></p>
<p>F1 baseline: IDF1 {float(baseline['IDF1']):.3f}၊ HOTA {float(baseline['HOTA']):.3f}၊ IDSW {baseline['IDSW']}၊ FP {baseline['FP']}၊ FN {baseline['FN']}၊ Frag {baseline['Frag']} ဖြစ်ပါတယ်။ Neural networks လေးမျိုးလုံးကို optimizer ဖြင့် weights တကယ် update လုပ်ပြီး learned scores ကို tracking decision တွင် အသုံးပြုထားပါတယ်။</p>
<img alt="All architecture means and seed variation" src="{embed(a.OUT/'architecture_comparison.png')}">
<h2>၂။ Model လေးမျိုး၏ တာဝန်</h2>
<pre>Pretrained YOLOv8n → own Kalman + F1 geometry
→ same eligible track/detection pairs
→ MLP OR GRU OR LSTM OR causal temporal CNN
→ sigmoid association score / learned veto
→ own IoU-ranked Hungarian → ID/lifecycle output</pre>
<p>Model လေးမျိုးလုံးက association score ကို သင်ယူတာဖြစ်ပြီး next-box coordinates ကို regress လုပ်ခြင်း၊ detector ကို ပြန် train လုပ်ခြင်း မဟုတ်ပါ။ PyTorch layers ဖြင့် ကိုယ်ပိုင် small scorers ကို ရေးထားပြီး own tracker ထဲ integrate လုပ်ထားပါတယ်။ GRU/LSTM low-level cells ကို from-scratch ရေးထားသည်ဟု မဆိုပါ။</p>
{models_table}
<p>MLP က observed history ကို flatten လုပ်ပါတယ်။ GRU/LSTM က observation အစဉ်ကို recurrent encoder ဖြင့် ဖတ်ပါတယ်။ TCN-style model က left-padded causal temporal convolutions နှစ်လွှာဖြင့် history pattern ကို ဖတ်ပါတယ်။ Model sizes နီးစပ်သော်လည်း exact parameter-matched မဟုတ်ပါ။</p>
<p>History ဆိုသည်မှာ နောက်ဆုံး observation 5 ခုအထိဖြစ်ပြီး consecutive frames 5 ခု ဖြစ်ချင်မှ ဖြစ်ပါမယ်။ Observation ages ကို features တွင် ထည့်ထားပါတယ်။ GRU/LSTM သည် unidirectional၊ packed valid lengths ဖြစ်ပါတယ်။ TCN သည် last valid step ကိုသာ head အတွက် ယူပြီး future/padded history leakage မရှိကြောင်း unit tests စစ်ထားပါတယ်။</p>
<h2>၃။ Seeds အားလုံး၏ အနှစ်ချုပ်</h2>{table_summary}
<p>Mean/SD သည် full-sequence OOF tracking run တစ်ခုစီမှ ရလာသော seed 3 ခု၏ summary ဖြစ်ပါတယ်။ Frame chunks ၏ IDF1/HOTA ကို average ယူခြင်း မဟုတ်ပါ။ Error bars သည် sample SD သာဖြစ်ပြီး statistical confidence intervals မဟုတ်ပါ။ Fixed0.50 နှင့် inner-validation cutoff နှစ်မျိုးလုံး ပြထားပါတယ်။</p>
<h2>၄။ Train data နှင့် split တူတူထားပုံ</h2>
<p>Expanded label pool 18,143 pairs မှ model တစ်ခုလျှင် {smallest}–{largest} pairs ကို training scenes အတွင်းသာ ရွေးပါတယ်။ Active positives ကို track တစ်ခုလျှင် 5 ခုအထိ cap လုပ်ထားပြီး lost positives/training negatives ကို ထိန်းထားပါတယ်။ Fold/seed တစ်ခုအတွင်း architecture လေးမျိုးလုံး၏ sampled indices နှင့် scaler အတိအကျတူပါတယ်။</p>
<p>Validation/test pairs က အရင် lost-only 233 labels — positive54 / negative179 — အတိုင်းပဲ ဖြစ်ပါတယ်။ Expanded training data အများစု active examples ဖြစ်သဖြင့် target lost cases ပိုများလာသည်ဟု မဆိုနိုင်ပါ။ Ignored/multiple/unanchored cases များကို အတင်း labels မပေးထားပါ။</p>
{folds_table}
<p>Test scene ကို weight fitting၊ normalization၊ early stopping၊ cutoff ရွေးချယ်မှုမှာ မသုံးပါ။ F1 နှင့် feature/label designs ကို ယခင်က ဒီ scenes တွေကိုကြည့်ပြီး လုပ်ထားသောကြောင့် pristine holdout claim မရှိပါ။</p>
<h2>၅။ Training policy</h2>
<p>Architecture လေးမျိုးလုံး AdamW lr0.001၊ weight decay0.001၊ batch64၊ max150 epochs၊ patience20၊ train-only scaling၊ weighted train BCE / unweighted validation BCE ကို သုံးပါတယ်။ Validation pair F0.5 ဖြင့် cutoff ရွေးပြီး tie ဖြစ်လျှင် ပိုမြင့်သော cutoff ရွေးပါတယ်။ Test scene score ကြည့်ပြီး hyperparameters/seed မရွေးပါ။ Pair F0.5 သည် tracking IDF1/HOTA မဟုတ်ကြောင်း သတိပြုပါ။</p>
{training_table}
<img alt="Actual model validation curves for prespecified fold and seed" src="{embed(a.OUT/'validation_curves.png')}">
<p>အပေါ်က curves သည် ပထမသတ်မှတ်ထားသော fold/seed ဖြစ်ပြီး best-run ရွေးပြခြင်း မဟုတ်ပါ။ Model တစ်ခုချင်း၏ best weights ကို inner-validation BCE ဖြင့်သာ ရွေးထားပါတယ်။</p>
<h2>၆။ Every model / seed / cutoff ရလဒ်</h2>{full_table}
<p>MLP fresh training 21 ခု၏ weights နှင့် 42 tracking exports သည် အရင် expanded MLP experiment နှင့် exact ဖြစ်ကြောင်း စစ်ထားပါတယ်။ ဒါက model အသစ်သုံးမျိုး ထည့်ချိန် baseline/training pipeline မတော်တဆပြောင်းခြင်း မရှိကြောင်း control ဖြစ်ပါတယ်။</p>
<h2>၇။ Neural gate က ဘယ်လောက် ပယ်သလဲ?</h2>{gate_table}
<p>Proposal rule သည် high IoU0.30 / low IoU0.50 အရင်အတိုင်း ဖြစ်ပါတယ်။ Learned veto သည် already-lost confirmed high/recovery pairs ကိုသာ ပြောင်းပါတယ်။ Active low၊ tentative confirmation၊ births၊ Kalman x/P equations မပြောင်းပါ။ Candidate gate အပြင်ဘက်မှ လူမှန် box ကို architecture လေးမျိုးလုံး မရွေးနိုင်ပါ။ Learned trajectory ပြောင်းလျှင် နောက် actual candidates အရေအတွက်လည်း ပြောင်းနိုင်ပါတယ်။</p>
<h2>၈။ Professor ကို ပြောနိုင်သည့် အချက်</h2>
<p>“MLP နဲ့ GRU ကိုသာမက LSTM နဲ့ small causal temporal CNN ကိုပါ train လုပ်ပြီး tracking matching process မှာ သုံးထားပါတယ်။ Model အားလုံးအတွက် data/splits/sampling/candidate gates ကို တူတူထားပြီး seeds3မျိုးနဲ့ နှိုင်းယှဉ်ပါတယ်။ Checkpoints84ခုလုံးမှာ learned weights ပြောင်းပြီး reload ပြန်စစ်ထားပါတယ်။ အားလုံးရဲ့ IDF1၊ HOTA၊ IDSW၊ FP၊ FN နဲ့ fragmentation ကို ပြထားပါတယ်။”</p>
<p>{finding} ဒီရလဒ်က chosen neural gate၊ geometry/history features၊ small lost-target labels နှင့် cutoff policy အတွက်သာ ဖြစ်ပါတယ်။ Neural-network architecture အားလုံး၏ အကောင်းဆုံးဖြစ်နိုင်သော performance ကို ဆုံးဖြတ်ခြင်း မဟုတ်ပါ။</p>
<h2>၉။ Verification နှင့် နောက်လုပ်နိုင်သော အချက်</h2>
<ul><li>84 actual weight updates / checkpoint reloads၊ 21 exact MLP weight reproductions၊ 14 exact F1/IoU controls ရှိပါတယ်။</li>
<li>26 methods ×2,652 frames =68,952 model-frame audit rows ဖြစ်ပြီး FP/FN/IDSW sums ကို full CLEAR totals နှင့် တိုက်စစ်ထားပါတယ်။</li>
<li>Identity/HOTA ကို full sequence များအပေါ် အကဲဖြတ်ပြီး evaluator combine_sequences ဖြင့် ပေါင်းထားပါတယ်။</li>
<li>GT သည် offline labels/evaluation အတွက်သာ ဖြစ်ပါတယ်။ Runtime inputs သည် current/past detection-derived tensors သာ ဖြစ်ပါတယ်။</li></ul>
<p>နောက်သီးခြား experiment အဖြစ် cutoff ကို whole-sequence inner-validation tracking metrics ဖြင့် ရွေးခြင်း၊ real ambiguous lost labels ပိုရခြင်း၊ proposal coverage ကို matched control ဖြင့် ပြန်စစ်ခြင်းတို့ လုပ်နိုင်ပါတယ်။ Architecture များထပ်ထည့်ရုံဖြင့် အထက်ပါ ကန့်သတ်ချက်များ မပျောက်ပါ။</p>
<p class="muted">Primary framework references: <a href="https://docs.pytorch.org/docs/2.14/generated/torch.nn.GRU.html">PyTorch GRU</a> · <a href="https://docs.pytorch.org/docs/2.14/generated/torch.nn.LSTM.html">LSTM</a> · <a href="https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv1d.html">Conv1d</a>. Standard layers are used inside the supplied model architecture code.</p>
<p class="muted">Files: architecture_summary.csv · combined_metrics.csv · metrics.csv · training_summary.csv · training_curves.csv · frame_audit.csv · plan.json · checks.json · models/*.pt</p></html>'''
    (a.OUT/'report_my.html').write_text(report)
    a.save(a.OUT/'analysis_checks.json',dict(architectures=4,checkpoints=84,all26_variants_disclosed=True,
        summary_is_seed_mean_not_frame_chunk_average=True,full_three_seed_primary_wins=[q['model']+'/'+q['cutoff_policy'] for q in positive],finding=finding))
    print(a.OUT/'report_my.html')


if __name__=='__main__':main()

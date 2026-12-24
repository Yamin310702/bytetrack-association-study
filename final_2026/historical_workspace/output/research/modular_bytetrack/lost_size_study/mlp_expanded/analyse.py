"""Report data expansion, all matched seeds and the precision/continuity trade-off."""
import base64,json,os
import numpy as np
import torch
import common as a
from network import PairMLP,transform
os.environ.setdefault('MPLCONFIGDIR',str(a.PROJECT/'ambiguity_recovery/results/every_frame_audit/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def table(headers,rows):
    import html
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'
def embed(p):return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()


def pair_statistics(root):
    pairs=a.read(root/'results/outer_pair_predictions.csv');rows=[]
    for seed in a.SEEDS:
        r=[q for q in pairs if int(q['seed'])==seed]
        y=np.array([int(q['label']) for q in r]);score=np.array([float(q['score']) for q in r])
        pos,neg=score[y==1],score[y==0]
        auc=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))
        for mode in ['fixed050','validation']:
            cut=np.full(len(r),.5) if mode=='fixed050' else np.array([float(q['cutoff']) for q in r])
            yes=score>=cut;tp=int((yes&(y==1)).sum());fp=int((yes&(y==0)).sum());fn=int((~yes&(y==1)).sum());tn=int((~yes&(y==0)).sum())
            rows.append(dict(seed=seed,mode=mode,TP=tp,FP=fp,FN=fn,TN=tn,precision=tp/(tp+fp) if tp+fp else 0,
                recall=tp/(tp+fn),pooled_OOF_AUC=auc))
    return rows


def fixed_failure_scores():
    metadata=[q for q in a.read(a.PREVIOUS/'results/pair_label_audit.csv') if int(q['label'])>=0]
    index=next(i for i,q in enumerate(metadata) if q['sequence']=='MOT17-10-FRCNN' and q['frame']=='45' and q['track_id']=='6' and q['det_index']=='6')
    with np.load(a.PREVIOUS/'results/training_pairs.npz') as f:
        b,h,ll=[f[k][index:index+1] for k in ['base','history','lengths']]
    rows=[]
    for seed in a.SEEDS:
        for name,root in [('small',a.PREVIOUS),('expanded',a.HERE)]:
            checkpoint=root/'models'/f'MOT17-10-FRCNN_s{seed}.pt'
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True);net=PairMLP();net.load_state_dict(saved['state_dict']);net.eval()
            scaler={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
            with torch.inference_mode():score=float(torch.sigmoid(net(*transform(b,h,ll,scaler)))[0])
            rows.append(dict(seed=seed,training=name,score=score,fixed050_accept=score>=.5,
                label=1,case='Original Scene10 frame373, baseline T6/GT26; fixed F1 feature tensor, not learned closed-loop state'))
    a.write(a.OUT/'fixed_failure_pair_scores.csv',rows);return rows


def main():
    a.verify();torch.set_num_threads(2)
    old={q['variant']:q for q in a.read(a.PREVIOUS/'results/combined_metrics.csv')}
    new={q['variant']:q for q in a.read(a.OUT/'combined_metrics.csv')}
    data=json.loads((a.OUT/'data_checks.json').read_text());fits=a.read(a.OUT/'training_summary.csv')
    oldfits=a.read(a.PREVIOUS/'results/training_summary.csv')
    comparisons=[]
    for seed in a.SEEDS:
        for mode in ['fixed050','validation']:
            name=f'MLP_s{seed}_{mode}';x,y=old[name],new[name]
            comparisons.append(dict(seed=seed,mode=mode,old_IDF1=float(x['IDF1']),new_IDF1=float(y['IDF1']),
                old_HOTA=float(x['HOTA']),new_HOTA=float(y['HOTA']),old_IDSW=int(x['IDSW']),new_IDSW=int(y['IDSW']),
                old_FP=int(x['FP']),new_FP=int(y['FP']),old_FN=int(x['FN']),new_FN=int(y['FN'])))
    a.write(a.OUT/'small_vs_expanded.csv',comparisons)
    pold=pair_statistics(a.PREVIOUS);pnew=pair_statistics(a.HERE)
    a.write(a.OUT/'heldout_pair_summary.csv',pnew)
    paired=[]
    for x,y in zip(pold,pnew,strict=True):paired.append(dict(seed=x['seed'],mode=x['mode'],
        old_precision=x['precision'],new_precision=y['precision'],old_recall=x['recall'],new_recall=y['recall'],
        old_AUC=x['pooled_OOF_AUC'],new_AUC=y['pooled_OOF_AUC']))
    a.write(a.OUT/'pair_small_vs_expanded.csv',paired)
    fixed=fixed_failure_scores()
    labels=[f"S{i+1} / {'0.50' if mode=='fixed050' else 'val'}" for i in range(3) for mode in ['fixed050','validation']]
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.5),layout='constrained')
    for ax,key in zip(axes,['IDF1','HOTA']):
        xx=np.arange(len(comparisons));v1=[q['old_'+key] for q in comparisons];v2=[q['new_'+key] for q in comparisons]
        ax.bar(xx-.19,v1,.38,label='233-label pilot',color='#c79770');ax.bar(xx+.19,v2,.38,label='expanded training',color='#8171aa')
        ax.axhline(float(new['F1_reference'][key]),color='#3f6a7f',ls='--',label='F1 baseline')
        ax.set_xticks(xx,labels,fontsize=9);ax.set_ylim(0,max(v1+v2+[float(new['F1_reference'][key])])*1.13)
        ax.set_title(key+' (higher is better)');ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,loc='lower left')
    fig.suptitle('Same MLP / same held-out lost pairs / expanded real training examples\nAll 3 seeds and both cutoff policies; no test-based best-seed selection',fontsize=13)
    fig.savefig(a.OUT/'comparison.png',dpi=155);plt.close(fig)
    baseline=new['F1_reference']
    result_table=table(['Model','IDF1 ↑','HOTA ↑','IDSW ↓','FP ↓','FN ↓','Frag ↓'],[[name,f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",q['IDSW'],q['FP'],q['FN'],q['Frag']] for name,q in new.items()])
    comparison_table=table(['Seed / cutoff','Old → new IDF1','Old → new HOTA','Old → new IDSW','Old → new FP','Old → new FN'],[[str(q['seed'])+' / '+q['mode'],f"{q['old_IDF1']:.3f} → {q['new_IDF1']:.3f}",f"{q['old_HOTA']:.3f} → {q['new_HOTA']:.3f}",str(q['old_IDSW'])+' → '+str(q['new_IDSW']),str(q['old_FP'])+' → '+str(q['new_FP']),str(q['old_FN'])+' → '+str(q['new_FN'])] for q in comparisons])
    pair_table=table(['Seed / cutoff','Old → new precision','Old → new recall','Old → new pooled OOF AUC'],[[str(q['seed'])+' / '+q['mode'],f"{q['old_precision']:.3f} → {q['new_precision']:.3f}",f"{q['old_recall']:.3f} → {q['new_recall']:.3f}",f"{q['old_AUC']:.3f} → {q['new_AUC']:.3f}"] for q in paired])
    failure_table=table(['Seed','Training','Score on same positive pair','Accepted at .50?'],[[q['seed'],q['training'],f"{q['score']:.4f}",q['fixed050_accept']] for q in fixed])
    data_rows=a.read(a.OUT/'data_inventory.csv')
    data_table=table(['Scene','All observed candidates','Labeled positive','Labeled negative','Lost positive','Lost negative'],[[q['sequence'],q['candidate_pairs'],q['positive'],q['negative'],q.get('lost_positive',0),q.get('lost_negative',0)] for q in data_rows])
    train_range=(min(int(q['train_pairs']) for q in fits),max(int(q['train_pairs']) for q in fits))
    old_range=(min(int(q['train_pairs']) for q in oldfits),max(int(q['train_pairs']) for q in oldfits))
    all_worse=all(float(q['IDF1'])<float(baseline['IDF1']) and float(q['HOTA'])<float(baseline['HOTA']) for n,q in new.items() if n.startswith('MLP'))
    report=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Expanded real MLP training data</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1200px;margin:auto;padding:30px;background:#fafbfd;color:#1c3043;line-height:1.95;font-size:15px}}h1,h2{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:33px}}table{{border-collapse:collapse;width:100%;background:white;font-size:12px;line-height:1.65}}th,td{{padding:9px;border:1px solid #d7e0e8;text-align:left}}th{{background:#ebf1f7}}.scroll{{overflow-x:auto}}img{{max-width:100%;height:auto}}.muted{{color:#536a7d}}li{{margin-bottom:9px}}</style>
<h1>MLP training data တိုးပြီး ပြန် train / test လုပ်ခြင်း</h1>
<p class="muted">29 November 2026 · same own MLP / same F1 runtime / same scene folds · 21 new checkpoints</p>
<h2>၁။ ဘာတွေ ပြီးသွားပြီလဲ?</h2>
<p><strong>Real labeled pairs 233 မှ {data['labeled']:,} ခုအထိ တိုးပြီး MLP ကို seed 3 မျိုး၊ folds 7 ခုဖြင့် ပြန် train လုပ်ပြီးပါပြီ။ သို့သော် ဒီ run မှာ F1 baseline ထက် IDF1/HOTA မတိုးသေးပါ။</strong> Extra active examples ကြောင့် false pairs ကို ပိုပယ်နိုင်သော်လည်း မှန်သော continuation pairs ကိုပါ ပိုပယ်မိနေပါတယ်။</p>
<p>အရင် small-data MLP နှင့် နှိုင်းယှဉ်လျှင် တချို့ seed/metrics ကောင်းလာပြီး တချို့ပိုဆိုးပါတယ်။ “Data ပိုများလျှင် အမြဲပိုကောင်းမယ်” ဟု ဒီရလဒ်က မပြပါ။</p>
<img alt="All paired small-data and expanded-training results" src="{embed(a.OUT/'comparison.png')}">
<h2>၂။ Training data ဘာတွေ တိုးသလဲ?</h2>
<p>အရင်က lost-high / lost-recovery pairs ကိုသာ label လုပ်ထားပါတယ်။ ယခု active-high နှင့် active-low candidate pairs ကိုပါ baseline F1 trajectory မှ observe လုပ်ထားပါတယ်။ Runtime matching ကို မပြောင်းပါ။</p>
<ul><li>All candidates: {data['candidates']:,}၊ labeled pairs: {data['labeled']:,}၊ unlabelled: {data['unlabelled']:,} ဖြစ်ပါတယ်။</li>
<li>Positive: {data['positive']:,}၊ negative: {data['negative']:,}။ ထပ်တိုး active positives {data['active_positive']:,} နှင့် active negatives {data['active_negative']:,} ပါပါတယ်။</li>
<li><strong>Lost-track labels ကတော့ အရင် 233 ခု — positive54 / negative179 — အတိုင်းပဲ ဖြစ်ပါတယ်။</strong> ဒီ 233 ခု၏ features နှင့် labels သည် အရင် pilot နှင့် အတိအကျတူကြောင်း စစ်ထားပါတယ်။</li></ul>
{data_table}
<p>ဒီအရေအတွက်က ယခင် scenes မှ observation pairs ပိုစုထားခြင်းဖြစ်ပြီး မတူညီသော scenes/လူအသစ်တွေ ရရှိခြင်း မဟုတ်ပါ။ Ambiguous၊ ignored၊ unanchored cases ကို အတင်း label မလုပ်ထားပါ။ Conservative label rules အတိုင်း ဖယ်ပြီး count ထားပါတယ်။</p>
<h2>၃။ Train/validation/test မရောအောင် ထိန်းထားပုံ</h2>
<p>Outer test 1 scene၊ inner validation 2 scenes၊ train 4 scenes ကို အရင်အတိုင်း ထားပါတယ်။ Expanded rows ထဲမှ training scenes ကိုသာ optimizer/scaler အတွက် သုံးပါတယ်။ Validation/test အတွက် အရင် 233 lost-only pairs ထဲက သက်ဆိုင်သော scenes ကိုပဲ သုံးထားပါတယ်။</p>
<p>Active positives ထဲမှာ track တစ်ခုလျှင် 5 examples အများဆုံး၊ positive budget ကို negative count ၏ 4 ဆအထိ seed သတ်မှတ်ပြီး sampling လုပ်ပါတယ်။ Lost positives နှင့် training-scene negatives အားလုံးကို ထိန်းထားပါတယ်။ ဒါကြောင့် actual training examples တစ် model လျှင် <strong>{old_range[0]}–{old_range[1]} မှ {train_range[0]}–{train_range[1]} ခု</strong> ဖြစ်လာပါတယ်။ Pool ထဲ 18,143 ရှိတာကို model တစ်ခုက အားလုံး train လုပ်ထားသည်ဟု မဆိုပါ။</p>
<p>Architecture 51→32→16→1၊ features၊ runtime neural-gate scope၊ max150 epochs၊ patience20၊ optimizer၊ threshold-selection policy၊ detector နှင့် F1 candidate gates တူတူထားပါတယ်။ Data composition/sampling ပြောင်းထားသော experiment ဖြစ်ပြီး sample count တစ်ခုတည်း၏ isolated effect ဟု မဆိုပါ။ Class weight ကို training counts မှ အရင် formula အတိုင်း ပြန်တွက်ထားတာကြောင့် actual value လည်း ပြောင်းနိုင်ပါတယ်။</p>
<h2>၄။ Actual tracking ရလဒ်အားလုံး</h2>{result_table}
<p>F1 baseline IDF1 44.400၊ HOTA 38.927၊ IDSW78 ဖြစ်ပါတယ်။ Expanded MLP six variants လုံးက ဒီ baseline ကို IDF1/HOTA ဖြင့် မကျော်ပါ။ FP နဲ့ fragmentation လျော့သည့်အခါ FN နှင့် IDSW တိုးနိုင်တဲ့ trade-off ကို တွဲပြရပါမယ်။</p>
<h2>၅။ အရင် small-data MLP နှင့် paired comparison</h2>{comparison_table}
<p>Seed/threshold rows အားလုံးကို ပြထားပြီး best seed တစ်ခုတည်း မရွေးပါ။ Inner-validation cutoff ကို validation labels ပေါ်မှသာ ရွေးထားပါတယ်။ Outer-test tracking metrics ကြည့်ပြီး ပြန်မရွေးပါ။</p>
<h2>၆။ Pair classification က ဘာကို ပြသလဲ?</h2>{pair_table}
<p>Seed1၊ cutoff0.50 မှာ precision 0.341→0.806 ဖြစ်ပေမယ့် positive recall 0.833→0.463 ကျသွားပါတယ်။ Pooled OOF AUC က 0.749→0.805 တိုးပါတယ်။ ဒါက ranking/classification တချို့ကောင်းလာသော်လည်း chosen operating point မှာ မှန်သော pairs ကို အလွန်ပယ်နေခြင်း ဖြစ်နိုင်ကြောင်း ပြပါတယ်။ AUC သည် pooled baseline-trajectory pair diagnostic သာဖြစ်ပြီး actual tracking IDF1/HOTA သို့မဟုတ် probability calibration မဟုတ်ပါ။</p>
<p>Pair F0.5 သည် precision ကို ပိုဦးစားပေးသော criterion ဖြစ်ပါတယ်။ Tracking မှာ မှန်သော continuation တစ်ခု ပယ်လိုက်ခြင်းက နောက် frames များတွင် lost/new-ID chain ဖြစ်စေနိုင်ပါတယ်။ Pair classification metric ကောင်းခြင်းတစ်ခုတည်းကို tracking improvement ဟု မယူပါ။</p>
<h2>၇။ ယခင် failure positive pair ကို fixed features ဖြင့် ပြန်စစ်ခြင်း</h2>{failure_table}
<p>ဒီ table သည် Scene10 original frame373 ၏ တူညီသော F1 feature tensor ကို models အဟောင်း/အသစ်ထဲ ထည့်စစ်ခြင်းပါ။ New closed-loop state တွင် အတိအကျတူသော candidate ရှိကြောင်း သက်သေမဟုတ်ပါ။ Illustration အတွက် post-hoc စစ်ထားခြင်းဖြစ်ပြီး parameter ရွေးရန် မသုံးပါ။</p>
<h2>၈။ သင်ယူရသော အချက်နှင့် နောက်အဆင့်</h2>
<p><strong>“ပို train” ထက် “runtime lost cases ကို ကိုယ်စားပြုသော data နဲ့ decision objective” က အရေးကြီးပါတယ်။</strong> ယခု ထပ်တိုး data အများစုသည် လွယ်သော active observations ဖြစ်ပြီး ခက်ခဲသော lost positives က 54 ခုပဲ ရှိနေသေးပါတယ်။ Active/lost distribution နှင့် global class weighting ကွာခြားမှုသည် ဖြစ်နိုင်သော explanation ဖြစ်သော်လည်း unique cause ဟု မသက်သေပြရသေးပါ။</p>
<p>နောက်သီးခြား experiment အဖြစ် cutoff ကို pair F0.5 အစား whole-sequence inner-validation tracking IDF1/HOTA နှင့် ရွေးခြင်းကို စမ်းနိုင်ပါတယ်။ Test scene ကို အဲဒီရွေးချယ်မှုမှာ မသုံးရပါ။ Ambiguous lost cases ကို reliable labels ဖြင့် ဖြည့်ခြင်းနှင့် runtime candidate coverage ကို matched control ဖြင့် စစ်ခြင်းလည်း လိုပါတယ်။ GRU ပြောင်းရုံက ဒီကန့်သတ်ချက်များကို အလိုအလျောက် မဖြေရှင်းနိုင်ပါ။</p>
<h2>၉။ Verification / scope</h2>
<ul><li>Collection replay နှင့် F1 reference exports scenes7 ခုလုံး exact ဖြစ်ပါတယ်။ IoU-validation control လည်း အရင် pilot နှင့် exact ဖြစ်ပါတယ်။</li>
<li>Runtime network/features code copies 3 ခုလုံး အရင် pilot နှင့် byte-identical ဖြစ်ပါတယ်။ New models 21 ခု၊ reload checks နှင့် trained-weight changes ရှိပါတယ်။</li>
<li>8 methods ×2,652 frames =21,216 frame audits ဖြစ်ပါတယ်။ Whole-sequence Identity/HOTA combine ကို သုံးထားပြီး chunk averages မဟုတ်ပါ။</li>
<li>GT သည် offline labels/evaluation အတွက်သာ ဖြစ်ပြီး runtime model input မဟုတ်ပါ။ Scenes အားလုံး previously inspected ဖြစ်လို့ pristine holdout/statistical-significance claim မရှိပါ။</li></ul>
<p class="muted">Files: data_inventory.csv · training_summary.csv · training_selection.csv · small_vs_expanded.csv · pair_small_vs_expanded.csv · combined_metrics.csv · frame_audit.csv · checks.json · plan.json</p></html>'''
    (a.OUT/'report_my.html').write_text(report)
    a.save(a.OUT/'analysis_checks.json',dict(all6_MLP_variants_below_F1_IDF1_HOTA=all_worse,
        expanded_labels=data['labeled'],original_lost_labels_unchanged=233,actual_train_range=list(train_range),
        identical_original_heldout_pairs=True,all_seeds_disclosed=True,GRU_trained=False))
    print(a.OUT/'report_my.html')


if __name__=='__main__':main()

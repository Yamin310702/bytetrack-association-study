"""Neural pilot report with all seeds, training proof and first-divergence audit."""
import base64,csv,json,os
from collections import Counter,defaultdict
from pathlib import Path
import common as a
os.environ.setdefault('MPLCONFIGDIR',str(a.PROJECT/'ambiguity_recovery/results/every_frame_audit/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def table(headers,rows):
    import html
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
def embed(path):return 'data:image/'+('jpeg' if path.suffix=='.jpg' else 'png')+';base64,'+base64.b64encode(path.read_bytes()).decode()


def first_divergence():
    labels={(q['sequence'],q['frame'],q['track_id'],q['det_index']):q for q in a.read(a.OUT/'pair_label_audit.csv')}
    candidates=a.read(a.OUT/'neural_candidate_events.csv');rows=[]
    method=f'MLP_s{a.SEEDS[0]}_fixed050'
    for ref in sorted((a.OUT/'MOT17/trackers/F1_reference/data').glob('*.txt')):
        def group(path):
            byframe=defaultdict(list)
            for r in csv.reader(path.open()):byframe[int(r[0])].append(r)
            return byframe
        x,y=group(ref),group(a.OUT/'MOT17/trackers'/method/'data'/ref.name)
        differing=[f for f in sorted(set(x)|set(y)) if x[f]!=y[f]]
        if not differing:continue
        frame=differing[0]
        for q in candidates:
            if q['sequence']==ref.stem and q['variant']==method and int(q['frame'])==frame and q['passed']=='False':
                label=labels.get((ref.stem,q['frame'],q['track_id'],q['det_index']))
                rows.append(dict(sequence=ref.stem,variant=method,frame=frame,
                    original_frame=label['original_frame'] if label else '',track_id=q['track_id'],
                    det_index=q['det_index'],stage=q['stage'],IoU=q['IoU'],score=q['score'],
                    label=label['label'] if label else '',reason=label['label_reason'] if label else '',
                    source_GT=label['source_GT'] if label else '',target_GT=label['target_GT'] if label else ''))
    a.write(a.OUT/'first_divergence_audit.csv',rows);return rows


def failure_figure():
    # Prespecified primary seed; first divergent same-GT rejected pair in Scene10.
    scene='MOT17-10-FRCNN';gid=26;method=f'MLP_s{a.SEEDS[0]}_fixed050'
    gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    expected={('F1_reference',45):6,('F1_reference',46):6,(method,45):None,(method,46):12}
    for i,m in enumerate(['F1_reference',method]):
        pred=np.loadtxt(a.OUT/'MOT17/trackers'/m/'data'/(scene+'.txt'),delimiter=',',ndmin=2)
        for j,frame in enumerate([45,46]):
            original=329+frame-1;path=Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{original:06d}.jpg'
            image=np.array(Image.open(path).convert('RGB'));g=gt[(gt[:,0]==frame)&(gt[:,1]==gid)][0,2:6].copy();g[2:]+=g[:2]
            ax=axes[i,j];ax.imshow(image);x,y,r,b=g
            ax.add_patch(Rectangle((x,y),r-x,b-y,fill=False,edgecolor='#00e59a',lw=2))
            ax.text(x,y-5,f'GT{gid}',color='#00e59a',fontsize=9,bbox=dict(facecolor='black',alpha=.6,pad=1,edgecolor='none'))
            tid=expected[m,frame]
            if tid is not None:
                row=pred[(pred[:,0]==frame)&(pred[:,1]==tid)][0,2:6].copy();row[2:]+=row[:2]
                xx,yy,rr,bb=row;ax.add_patch(Rectangle((xx,yy),rr-xx,bb-yy,fill=False,edgecolor='#68c9ff',lw=2))
                ax.text(xx,yy+10,f'T{tid}',color='#68c9ff',fontsize=9,bbox=dict(facecolor='black',alpha=.6,pad=1,edgecolor='none'))
            ax.set_xlim(max(0,x-45),min(image.shape[1],r+45));ax.set_ylim(min(image.shape[0],b+35),max(0,y-35));ax.axis('off')
            ax.set_title(f'{m}\nOriginal {original}: '+('no matched output for GT26' if tid is None else f'GT26 -> T{tid}'),fontsize=9)
    fig.suptitle('Actual failure: correct lost-track pair rejected at score 0.078 < 0.50\nNext frame: new identity in the neural rollout',fontsize=12)
    path=a.OUT/'failure_case.jpg';fig.savefig(path,dpi=130,pil_kwargs={'quality':88});plt.close(fig);return path


def main():
    plan=a.verify();metrics=a.read(a.OUT/'combined_metrics.csv');fits=a.read(a.OUT/'training_summary.csv')
    data=json.loads((a.OUT/'data_checks.json').read_text());pair=a.read(a.OUT/'outer_pair_predictions.csv')
    inventory=a.read(a.OUT/'data_inventory.csv');divergences=first_divergence()
    primary=f'MLP_s{a.SEEDS[0]}_fixed050'
    baseline=next(q for q in metrics if q['variant']=='F1_reference')
    named={'F1_reference':'F1 baseline','IoU_validation_gate':'IoU val gate'}
    for i,seed in enumerate(a.SEEDS,1):
        named[f'MLP_s{seed}_fixed050']=f'MLP seed{i} / 0.50'
        named[f'MLP_s{seed}_validation']=f'MLP seed{i} / val'
    fig,axes=plt.subplots(1,2,figsize=(14,5.8),layout='constrained')
    colors=['#647b90','#87aac1']+['#ca9169','#8c70aa']*3
    for ax,key in zip(axes,['IDF1','HOTA']):
        vals=[float(q[key]) for q in metrics];xx=np.arange(len(metrics));ax.bar(xx,vals,color=colors)
        for x,v in zip(xx,vals):ax.text(x,v+.2,f'{v:.2f}',ha='center',fontsize=8)
        ax.set_xticks(xx,[named[q['variant']] for q in metrics],rotation=40,ha='right',fontsize=8)
        ax.set_ylim(0,max(vals)*1.13);ax.set_title(key+' (higher is better)');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Own MLP learned association gate: all seeds and both cutoffs\nOOF closed-loop tracking / same YOLOv8n and F1 candidate proposal',fontsize=14)
    fig.savefig(a.OUT/'comparison.png',dpi=155);plt.close(fig)
    curves=a.read(a.OUT/'training_curves.csv');first=plan['folds'][0]['test']
    rr=[q for q in curves if q['test_scene']==first and int(q['seed'])==a.SEEDS[0]]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    ax.plot([int(q['epoch']) for q in rr],[float(q['train_weighted_BCE']) for q in rr],label='weighted train BCE')
    ax.plot([int(q['epoch']) for q in rr],[float(q['validation_BCE']) for q in rr],label='unweighted inner-validation BCE')
    ax.set(xlabel='Epoch',ylabel='Loss',title='First prespecified fold / first seed (not best-model selection)');ax.legend();ax.spines[['top','right']].set_visible(False)
    fig.savefig(a.OUT/'learning_curve.png',dpi=150);plt.close(fig)
    pair_rows=[]
    for seed in a.SEEDS:
        pp=[q for q in pair if int(q['seed'])==seed]
        for mode in ['fixed050','validation']:
            tp=fp=fn=tn=0
            for q in pp:
                yes=float(q['score'])>=(.5 if mode=='fixed050' else float(q['cutoff']));label=int(q['label'])
                tp+=yes and label==1;fp+=yes and label==0;fn+=(not yes) and label==1;tn+=(not yes) and label==0
            pair_rows.append(dict(seed=seed,mode=mode,TP=tp,FP=fp,FN=fn,TN=tn,
                precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0))
    a.write(a.OUT/'heldout_pair_summary.csv',pair_rows)
    metric_table=table(['Method','IDF1 ↑','HOTA ↑','FP ↓','FN ↓','IDSW ↓','Frag ↓'],[[named[q['variant']],f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",q['FP'],q['FN'],q['IDSW'],q['Frag']] for q in metrics])
    dataset_table=table(['Scene','Candidate pairs','Labeled positives','Labeled negatives','Usable total'],[[q['sequence'],q['candidate_pairs'],q.get('positive',0),q.get('negative',0),int(q.get('positive',0))+int(q.get('negative',0))] for q in inventory])
    split_table=table(['Outer test','Inner validation (2)','Training (4)'],[[q['test'],', '.join(q['validation']),', '.join(q['training'])] for q in plan['folds']])
    pair_table=table(['Seed','Cutoff','TP','FP','FN','TN','Precision','Recall'],[[q['seed'],q['mode'],q['TP'],q['FP'],q['FN'],q['TN'],f"{q['precision']:.3f}",f"{q['recall']:.3f}"] for q in pair_rows])
    div_table=table(['Scene','Original frame','Track / detection','MLP score','Label','Why label excluded/assigned'],[[q['sequence'],q['original_frame'],'T'+q['track_id']+' / D'+q['det_index'],f"{float(q['score']):.3f}",q['label'],q['reason']] for q in divergences])
    model_table=table(['Test scene','Seed','Train / val pairs','Best epoch','Val cutoff','Weights changed','Reload verified'],[[q['test_scene'],q['seed'],q['train_pairs']+' / '+q['validation_pairs'],q['best_epoch'],q['cutoff'],q['weights_changed'],q['reload_verified']] for q in fits])
    failure=failure_figure()
    reject=a.read(a.OUT/'replay_inventory.csv')
    rejection_table=table(['Method','Closed-loop proposals','Rejected'],[[named[m],sum(int(q.get('candidates') or 0) for q in reject if q['variant']==m),sum(int(q.get('rejected') or 0) for q in reject if q['variant']==m)] for m in named if m!='F1_reference'])
    result=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Own MLP tracking gate — Burmese research report</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1200px;margin:auto;padding:30px;line-height:1.95;font-size:15px;color:#1c3042;background:#fafbfd}}h1,h2,h3{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:35px}}h3{{font-size:17px}}table{{border-collapse:collapse;background:white;width:100%;font-size:12px;line-height:1.65}}th,td{{padding:9px;border:1px solid #d6e0e8;text-align:left}}th{{background:#eaf1f7}}.scroll{{overflow-x:auto}}img{{width:100%;height:auto}}pre{{line-height:1.6;overflow:auto;background:#eaf1f7;padding:18px}}.muted{{color:#53697c}}li{{margin-bottom:8px}}a{{color:#17668c}}</style>
<h1>ကိုယ်ပိုင် MLP ကို tracking process ထဲ ထည့်ပြီး train / test လုပ်ခြင်း</h1>
<p class="muted">29 November 2026 · YOLOv8n + own F1 tracker · 7 scene folds × 3 seeds = 21 trained checkpoints</p>
<h2>၁။ အဓိကအဖြေ</h2>
<p><strong>MLP ကို တကယ် train လုပ်ပြီး tracking decision မှာ သုံးထားပါတယ်။ သို့သော် ဒီ pilot မှာ F1 baseline ထက် ပိုမကောင်းပါ။</strong> Fixed 0.50 နှင့် inner-validation ဖြင့် ရွေးထားသော cutoff နှစ်မျိုးလုံးမှာ seed 3 မျိုးလုံး၏ IDF1/HOTA ကျပြီး IDSW တိုးပါတယ်။ FP တချို့လျော့သော်လည်း မှန်သော matching များကိုပါ ပယ်မိနိုင်ပါတယ်။</p>
{metric_table}<img alt="All model seeds, both cutoff policies" src="{embed(a.OUT/'comparison.png')}">
<p>ဒီ finding သည် MLP/GRU အားလုံး မကောင်းဟု မဆိုလိုပါ။ ဒီ feature set၊ conservative small training data၊ candidate proposal နှင့် learned-veto design အတွက် ရလဒ်ဖြစ်ပါတယ်။ Best seed ကို outer test ကြည့်ပြီး final result အဖြစ် မရွေးပါ။</p>
<h2>၂။ Neural network က ဘယ်နေရာမှာ အလုပ်လုပ်သလဲ?</h2>
<pre>YOLOv8n detections → own Kalman + F1 matching geometry
→ unchanged IoU candidate gates
→ already-lost track pairs: MLP association score
→ score below cutoff: reject this edge
→ own Hungarian: cardinality first, summed IoU second
→ normal track update / lost / birth / confirmation</pre>
<p>MLP က lost confirmed track ၏ high-score matching နှင့် extra gap1 recovery တွင်သာ gate လုပ်ပါတယ်။ Active low-stage၊ tentative confirmation နှင့် births ကို neural gate မလုပ်ပါ။ Surviving edges ကို IoU ဖြင့် ဆက် rank လုပ်ပါတယ်။ Neural score ကို Hungarian objective အဖြစ် မပြောင်းထားပါ။</p>
<p>F1 နှင့် IoU proposal rule တူပါတယ်။ High gate 0.30 / low gate 0.50 မမီသော လူမှန် box ကို MLP က ပြန်ယူမပေးနိုင်ပါ။ Learned veto ကြောင့် နောက်ပိုင်း trajectory ပြောင်းလျှင် actual candidate pairs လည်း ပြောင်းနိုင်ပါတယ်။</p>
<h2>၃။ MLP architecture နှင့် equations</h2>
<pre>Input = 16 current-pair features
      + 5 past observations × 6 features
      + 5 padding-mask values = 51

51 → Linear(32) → ReLU → Linear(16) → ReLU → Linear(1)
z = MLP(features)
score = sigmoid(z)
accept edge if score ≥ cutoff

loss = −[positive_weight × y × log(score)
         + (1−y) × log(1−score)]</pre>
<p>Trainable parameters 2,209 ခု ရှိပါတယ်။ Current features မှာ IoU၊ center differences၊ size ratios၊ detector confidence၊ gap၊ uncertainty/NIS၊ velocity၊ last score နှင့် stage ပါပါတယ်။ History က အတိတ် observed boxes/scores/times 5 ခုအထိ ဖြစ်ပြီး current/future observation မပါပါ။ GT ID၊ scene ID ကို features ထဲ မထည့်ပါ။</p>
<p>PyTorch <a href="https://docs.pytorch.org/docs/2.14/generated/torch.nn.BCEWithLogitsLoss.html">BCEWithLogitsLoss</a> ဖြင့် logits ကို train လုပ်ပြီး inference မှာ sigmoid သုံးပါတယ်။ Score 0.50 သည် calibrated same-person probability 50% ဟု မဆိုလိုပါ။</p>
<h2>၄။ Training labels ဘယ်လိုရသလဲ?</h2>
<p>F1 baseline trajectory မှ candidate {data['candidates']} ခု ရရှိပြီး conservative labels {data['labeled']} ခုသာ အသုံးပြုနိုင်ပါတယ် — <strong>positive {data['positive']} / negative {data['negative']}</strong>။ Source track ၏ last observation မှာ CLEAR GT owner သိရပြီး recent consistent GT matches အနည်းဆုံး 2 ခု ရှိမှ source ကို label လုပ်ပါတယ်။ Candidate က unique valid pedestrian GT နှင့် IoU ≥0.50 ရှိလျှင် same owner = positive၊ other owner = negative ဖြစ်ပါတယ်။ Valid GT support မရှိလျှင် negative၊ ignored/multiple support ဖြစ်လျှင် မသတ်မှတ်ပါ။</p>
{dataset_table}
<p>ဒါက physical identity အပြည့်အဝ မှန်သော manual labels မဟုတ်ပါ။ အရင် geometry/CLEAR evaluation မှ conservative proxy labels ဖြစ်ပါတယ်။ Unanchored၊ ambiguous cases များစွာကို training မှ ဖယ်ထားလို့ runtime distribution နှင့် မတူနိုင်ပါ။ Features/labels စုစဉ် scorer ကို all-ones ပြန်ပေးပြီး F1 output မပြောင်းကြောင်း scenes 7 ခုလုံး byte-for-byte စစ်ထားပါတယ်။</p>
<h2>၅။ Scene အလိုက် train / validation / test ခွဲထားပုံ</h2>{split_table}
<p>Test scene ကို scaler fitting၊ optimizer၊ early stopping သို့မဟုတ် cutoff ရွေးချယ်မှုမှာ မသုံးပါ။ Inner validation scenes 2 ခု၊ training scenes 4 ခု သုံးပါတယ်။ Seeds 3 ခုလုံး အစကတည်းက သတ်မှတ်ထားပါတယ်။ AdamW lr 0.001၊ batch64၊ max150 epochs၊ patience20၊ train-only scaler၊ weighted train BCE / unweighted validation BCE ဖြစ်ပါတယ်။ Val cutoff ကို pair F0.5 အမြင့်ဆုံးဖြင့် ရွေးပြီး ties တွင် ပိုမြင့်သော cutoff ရွေးပါတယ်။ Pair F-score သည် closed-loop tracking metric မဟုတ်ပါ။</p>
<p>F1 ကို ယခင်က ဒီ scenes တွေပေါ်မှာ development လုပ်ထားတာကြောင့် neural train/test scene ခွဲခြင်းက retrospective bias အားလုံးကို မဖယ်နိုင်ပါ။ ဒီ pilot ကို pristine unseen validation ဟု မခေါ်ပါ။</p>
<h2>၆။ Training တကယ်ဖြစ်ကြောင်း အထောက်အထား</h2>
<p>Checkpoints 21 ခုလုံးမှာ initialization မှ weights ပြောင်းကြောင်း စစ်ပြီး disk မှ ပြန် load လုပ်သော logits တူကြောင်း စစ်ထားပါတယ်။ အောက်က learning curve သည် ပထမသတ်မှတ်ထားသော fold နှင့် seed ဖြစ်ပြီး best seed ကို ရွေးပြထားခြင်း မဟုတ်ပါ။ Train/validation loss weighting မတူတာကြောင့် absolute heights ကို generalization gap အဖြစ် တိုက်ရိုက်မယူပါ။</p>
<img alt="Actual neural training curve" src="{embed(a.OUT/'learning_curve.png')}">{model_table}
<h2>၇။ Held-out pair classification နှင့် actual tracking ကို ခွဲကြည့်ခြင်း</h2>{pair_table}
<p>ဒီ pair table သည် baseline F1 trajectory မှ outer-test pairs ကို ခွဲခြင်းဖြစ်ပါတယ်။ Actual learned closed-loop trajectory ၏ အားလုံးသော candidate pairs မဟုတ်ပါ။ Pair precision တိုးခြင်းတစ်ခုတည်းက IDF1/HOTA တိုးမည်ဟု မဆိုလိုပါ။</p>{rejection_table}
<h2>၈။ Actual failure — မှန်သော pair ကို MLP က ပယ်လိုက်ခြင်း</h2>
<p>Primary seed 20261129၊ cutoff0.50 အတွက် Scene10 ၏ first output divergence သည် original frame373 ဖြစ်ပါတယ်။ T6 / GT26 ၏ candidate IoU 0.339 သည် high gate0.30 မီပြီး conservative label က same-GT positive ဖြစ်ပါတယ်။ သို့သော် MLP score 0.078 သာရလို့ ပယ်လိုက်ပါတယ်။</p>
<p>အဲဒီ frame မှာ F1 TP6 / FN14 မှ neural TP5 / FN15 ဖြစ်သွားပါတယ်။ နောက် original frame374 မှာ GT26 ကို T12 အသစ်နှင့် confirm လုပ်ပြီး CLEAR IDSW တစ်ခု ဖြစ်ပါတယ်။ F1 က T6 ကို ဆက်ထိန်းထားပါတယ်။ ဤဥပမာမှာ အရင် frames outputs တူပြီး neural veto မှ စတင်ကွဲသွားတာကို စစ်ထားပါတယ်။</p>
<img alt="True continuation vetoed, then a new ID confirmed" src="{embed(failure)}">
<h2>၉။ ပထမဆုံး ကွဲသွားသော အခြား frames</h2>{div_table}
<p>First-divergence rows 5 ခုထဲမှ 3 ခုသည် training label rules အရ unanchored/ambiguous ကြောင့် ဖယ်ထားရသော အမျိုးအစား ဖြစ်ပါတယ်။ ဒါက conservative labeled training subset နှင့် runtime cases ကွာခြားမှုကို ပြပါတယ်။ ဒီအချက်တစ်ခုတည်းက အားလုံးသော performance ကျဆင်းမှုကို အကြောင်းရင်းတစ်ခုတည်းဖြင့် သက်သေပြခြင်း မဟုတ်ပါ။</p>
<h2>၁၀။ Professor ကို ဘယ်လိုပြောနိုင်သလဲ?</h2>
<p>“ကိုယ်ပိုင် tracker ထဲမှာ MLP association gate ကို ထည့်ပြီး train လုပ်ထားပါတယ်။ Current geometry နဲ့ observation history ကို features အဖြစ် သုံးပြီး scene အလိုက် train/validation/test ခွဲပါတယ်။ Model weights တကယ်ပြောင်းပြီး checkpoint ပြန် load လုပ်နိုင်ကြောင်း စစ်ထားပါတယ်။ သို့သော် ဒီ pilot မှာ baseline F1 ထက် tracking performance မတိုးပါဘူး။ မှန်သော continuation ကို neural gate က ပယ်မိပြီး ID အသစ်ဖြစ်သွားတဲ့ failure ကို ရှာတွေ့ပါတယ်။”</p>
<h2>၁၁။ နောက်လုပ်သင့်သော အချက်</h2>
<p>လက်ရှိ F1 ကို reliable baseline အဖြစ် ထိန်းထားပြီး MLP ကို experimental module အဖြစ် ပြပါ။ အရင်ဆုံး real labeled pairs ပိုရရန်နှင့် runtime ambiguous/unanchored cases ကို ဘယ်လို label လုပ်မလဲ စီစဉ်ရပါမယ်။ Candidate gate အပြင်ဘက်မှ လူမှန် box များအတွက် proposal coverage ကို matched control နှင့် သီးခြားစမ်းရပါမယ်။ GRU က history သုံးပုံကို ပြောင်းနိုင်ပေမယ့် data/candidate limitation ကို အလိုအလျောက် မဖြေရှင်းနိုင်ပါ။ ယခု run မှာ GRU မtrain ရသေးပါ။</p>
<p class="muted">Audit: original F1 sources မပြောင်းပါ။ All 8 methods × 2,652 frames = 21,216 model-frame audits၊ 21 trained checkpoints၊ 7 exact F1 reference exports ရှိပါတယ်။ Buffer-FPS adapter bug ကို training မစမီ control check က ဖမ်းပြီး ပြင်ထားသော record ကို protocol_amendment.json နှင့် protocol_revisions တွင် သိမ်းထားပါတယ်။</p>
<p class="muted">Files: plan.json · training_pairs.npz · data_inventory.csv · training_summary.csv · training_curves.csv · validation_thresholds.csv · outer_pair_predictions.csv · combined_metrics.csv · metrics.csv · frame_audit.csv · first_divergence_audit.csv · checks.json · models/*.pt</p></html>'''
    (a.OUT/'report_my.html').write_text(result)
    a.save(a.OUT/'analysis_checks.json',dict(all_seed_results_disclosed=True,
        baseline_beats_all6_MLP_variants_on_IDF1_HOTA=all(float(q['IDF1'])<float(baseline['IDF1']) and float(q['HOTA'])<float(baseline['HOTA']) for q in metrics if q['variant'].startswith('MLP')),
        first_divergence_rows=len(divergences),primary_failure=dict(scene='MOT17-10-FRCNN',original_frame=373,GT=26,old_track=6,new_track_at374=12,score=.07839905470609665),
        all21_weight_changes_and_reloads=True))
    print(a.OUT/'report_my.html')


if __name__=='__main__':main()

"""Offline scientific plots and Burmese explanation, not a tracking claim."""
from pathlib import Path
import sys,json,csv,html,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
sys.path.insert(0,str(HERE))
import run as r

def read(name):return list(csv.DictReader((OUT/name).open()))
def pct(v):return f'{float(v)*100:.2f}%'
def main():
    summary=json.loads((OUT/'summary.json').read_text());metrics=summary['metrics'];rank=summary['ranking']
    chosen=[m for m in metrics if m['partition']=='evaluation' and m['rule']=='validation_F1']
    cosine=next(m for m in chosen if m['method']=='cosine');neural=[m for m in chosen if m['method']=='MLP']
    means={key:dict(mean=float(np.mean([m[key] for m in neural])),sd=float(np.std([m[key] for m in neural],ddof=1))) for key in ['F1','AUC','precision','recall','FPR','accuracy']}
    table='<table><tr><th>Method</th><th>Threshold (validation)</th><th>F1 ↑</th><th>AUC ↑</th><th>Precision ↑</th><th>Recall ↑</th><th>FPR ↓</th></tr>'
    for m in chosen:
        table+=f"<tr><td>{m['method']} {m['seed'] or ''}</td><td>{m['threshold']:.3f}</td>"+''.join(f'<td>{pct(m[k])}</td>' for k in ['F1','AUC','precision','recall','FPR'])+'</tr>'
    table+='</table>'
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,k in zip(axes,['F1','AUC','FPR']):
        vals=[cosine[k],means[k]['mean']];sd=[0,means[k]['sd']]
        ax.bar(['Cosine','Pair MLP\n3-seed mean'],np.array(vals)*100,yerr=np.array(sd)*100,capsize=5,color=['#81909e','#7662bd'])
        ax.set_title(k+(' (lower better)' if k=='FPR' else ' (higher better)'));ax.set_ylabel('%');ax.set_ylim(0,100)
        for i,v in enumerate(vals):ax.text(i,v*100+2,f'{v*100:.2f}',ha='center')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Identity verification only | scene-disjoint development evaluation\nError bars: sample SD across 3 seeds; not confidence intervals')
    fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
    epochs=read('epochs.csv');fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for seed in r.SEEDS:
        a=[v for v in epochs if int(v['seed'])==seed]
        for ax,key in zip(axes,['train_BCE','validation_BCE']):ax.plot([int(v['epoch']) for v in a],[float(v[key]) for v in a],label=str(seed));ax.set_title(key);ax.set_xlabel('epoch');ax.legend()
    fig.savefig(OUT/'learning.png',dpi=160);plt.close(fig)
    # Deterministic first-seed post-hoc examples, never best-seed selection.
    pairs=read('evaluation_pairs.csv');scorefile=np.load(OUT/'evaluation_scores.npz');scores=scorefile[f'MLP_{r.SEEDS[0]}'];cos=scorefile['cosine_0']
    nt=next(m['threshold'] for m in neural if m['seed']==r.SEEDS[0]);ct=cosine['threshold'];labels=np.load(OUT/'evaluation_pairs.npz')['y'].astype(bool)
    kinds=[('Correct SAME',labels&(scores>=nt)),('Correct DIFFERENT',~labels&(scores<nt)),
           ('False SAME',~labels&(scores>=nt)),('Missed SAME',labels&(scores<nt)),
           ('Cosine wrong / MLP correct',((cos>=ct)!=labels)&((scores>=nt)==labels))]
    ids=[]
    for name,mask in kinds:
        eligible=np.flatnonzero(mask);ids.append((name,int(eligible[0])) if len(eligible) else (name,None))
    fontpath='/System/Library/Fonts/Supplemental/Arial.ttf'
    font=ImageFont.truetype(fontpath,16);small=ImageFont.truetype(fontpath,14)
    canvas=Image.new('RGB',(1000,330*len(ids)), '#f5f3fa');d=ImageDraw.Draw(canvas);provenance=[]
    caches={}
    for row,(title,i) in enumerate(ids):
        top=row*330;d.text((12,top+8),title,fill='#27243e',font=font)
        if i is None:d.text((12,top+50),'No such sampled case',fill='black',font=font);continue
        m=pairs[i];scene=m['scene']
        if scene not in caches:caches[scene]=np.load(r.p.OUT/'source_caches'/f'{scene}.npz')['boxes']
        for col,(field,idxfield,gtfield) in enumerate([('frame','source_index','source_GT'),('target_frame','target_index','target_GT')]):
            f=int(m[field]);box=caches[scene][int(m[idxfield]),:4]
            im=Image.open(r.p.DATA/scene/'img1'/f'{f:06d}.jpg').convert('RGB');w,h=im.size
            x1,y1,x2,y2=box;padx=.1*(x2-x1);pady=.1*(y2-y1)
            rect=(max(0,int(x1-padx)),max(0,int(y1-pady)),min(w,int(x2+padx)),min(h,int(y2+pady)))
            crop=im.crop(rect);scale=min(210/crop.width,245/crop.height)
            crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
            canvas.paste(crop,(12+col*235,top+55))
            d.text((12+col*235,top+32),f'frame {f}, GT {m[gtfield]}',font=small,fill='black')
        d.text((500,top+70),f"True: {'SAME' if labels[i] else 'DIFFERENT'} | gap {m['gap']} frames",font=font,fill='black')
        d.text((500,top+105),f'MLP score {scores[i]:.3f}, threshold {nt:.3f}',font=font,fill='black')
        d.text((500,top+140),f'Cosine {cos[i]:.3f}, threshold {ct:.3f}',font=font,fill='black')
        d.text((500,top+180),scene+' | '+m['kind'],font=small,fill='black')
        provenance.append({**m,'category':title,'pair_index':i,'MLP_score':float(scores[i]),'cosine':float(cos[i])})
    canvas.save(OUT/'examples.jpg',quality=92)
    r.save('example_provenance.json',dict(seed=r.SEEDS[0],selection='First sampled case in each category, post-hoc qualitative only, GT used for offline labels/crops.',cases=provenance))
    ranking='<table><tr><th>Method</th><th>Queries</th><th>Top-1 ↑</th><th>MRR ↑</th></tr>'
    for m in rank:ranking+=f"<tr><td>{m['method']} {m['seed'] or ''}</td><td>{m['queries']}</td><td>{pct(m['top1'])}</td><td>{m['MRR']:.4f}</td></tr>"
    ranking+='</table>'
    data=read('data_summary.csv');datat='<table><tr><th>Split</th><th>Pairs</th><th>Same</th><th>Different</th><th>Source identities</th></tr>'
    for a in data:datat+='<tr>'+''.join('<td>'+a[k]+'</td>' for k in ['partition','pairs','positive','negative','identities'])+'</tr>'
    datat+='</table>'
    meantext=' / '.join(f"{k}: {means[k]['mean']*100:.2f} ± {means[k]['sd']*100:.2f}%" for k in ['F1','AUC','FPR'])
    better=means['F1']['mean']>cosine['F1'] and means['AUC']['mean']>cosine['AUC']
    conclusion=('MLP က ဒီ pair dataset ပေါ်မှာ cosine ထက် ပျမ်းမျှ F1 နဲ့ AUC ပိုကောင်းပါတယ်။' if better else 'MLP က cosine ထက် F1 နဲ့ AUC နှစ်ခုလုံး ပျမ်းမျှပိုကောင်းတယ်လို့ မဆိုနိုင်သေးပါ။')
    text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><title>V6 — Same person or different?</title>
<style>body{{font-family:Arial,"Myanmar Sangam MN",sans-serif;background:#f4f2f8;color:#26233a;line-height:1.9;max-width:1100px;margin:auto;padding:35px}}section{{background:white;padding:28px;margin:20px 0;border-radius:18px}}h1,h2{{color:#51428a}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%;border-radius:10px}}.box{{background:#eeebfa;padding:18px;border-radius:12px}}code{{background:#eee;padding:3px}}a{{color:#6145af}}</style>
<h1>V6: လူတူသလား၊ လူမတူဘူးလား?</h1><p>2026-12-01 • Frozen YOLOv8n feature + ကိုယ်ပိုင် Pair MLP • Tracking recovery ကို သီးခြားဖယ်ထားသော experiment</p>
<section><h2>၁။ ဒီတစ်ခါ မေးခွန်း</h2><p>အရင် frame ထဲက လူတစ်ယောက်နဲ့ နောက် frame ထဲက လူတစ်ယောက်ဟာ တူညီတဲ့လူလား? Model ကို <b>same=1 / different=0</b> သင်ပါတယ်။ Model ထဲမှာ GT ID၊ scene ID၊ IoU၊ Kalman prediction၊ frame gap တို့ကို input အဖြစ် မထည့်ပါဘူး။</p><div class="box">{conclusion} ဒါက <b>pair verification</b> ရလဒ်ပါ။ Tracker ထဲထည့်ပြီး IDSW၊ FP၊ FN လျော့သွားပြီဆိုတဲ့ အဓိပ္ပါယ် မဟုတ်ပါ။</div></section>
<section><h2>၂။ Model နဲ့ backpropagation</h2><p>လူ box A → frozen YOLO P3 feature <b>a∈R⁶⁴</b><br>လူ box B → frozen YOLO P3 feature <b>b∈R⁶⁴</b></p>
<p><b>x = [|a−b|, a⊙b] ∈ R¹²⁸</b><br>128 → Linear64 → ReLU → Linear16 → ReLU → Linear1 → logit z<br><b>score = sigmoid(z) = 1/(1+exp(−z))</b></p>
<p>|a−b| က ဘယ်နေရာတွေ ကွာသလဲကို ပြပါတယ်။ a⊙b က feature နှစ်ခု ဘယ်လိုတွဲဖြစ်သလဲကို ပြပါတယ်။ A/B အစဉ်ပြောင်းလည်း input မပြောင်းတဲ့ symmetric model ဖြစ်ပါတယ်။</p>
<p><b>Loss = −[y log(score)+(1−y)log(1−score)]</b> ကို <code>BCEWithLogitsLoss</code> နဲ့ တည်ငြိမ်စွာတွက်ပါတယ်။ <code>loss.backward()</code> က MLP weight gradients တွက်ပေးပြီး <code>optimizer.step()</code> က weights ပြင်ပါတယ်။ <b>YOLO weights မပြောင်းပါဘူး။ MLP ပဲ train ပါတယ်။</b> Trainable parameters = 9,313။ ReLU က hidden layers မှာ၊ sigmoid က prediction output မှာ ပါပါတယ်။</p>
<p>Score က 0..1 ဖြစ်ပေမယ့် 0.8 ကို လက်တွေ့ 80% မှန်မယ်လို့ calibration မစစ်ဘဲ မဆိုနိုင်ပါ။ Threshold ကို method တစ်ခုချင်းရဲ့ validation scores အားလုံးပေါ်မှာ exact F1 အကောင်းဆုံးဖြစ်အောင် ရွေးပြီး test အတွက် မပြောင်းပါ။ မူလ .005 grid က cosine scores စုနေခြင်းကို မတိကျနိုင်လို့ methods အားလုံးအတွက် ပြင်ထားပါတယ်။ မူလရလဒ်တွေကို initial_coarse_grid မှာ သိမ်းထားပြီး model ပြန်မ train ပါဘူး။ 0.5 fixed results လည်း metrics.csv မှာ ပါပါတယ်။</p></section>
<section><h2>၃။ Data နဲ့ split</h2>{datat}<p>Train = MOT17-04/05/11; validation = MOT17-09; evaluation = MOT17-13။ ဒီ run အတွင်း scene-qualified person IDs မရောပါဘူး။ သို့သော် အဲဒီ scenes တွေကို ယခင် research မှာ ကြည့်ထားပြီးဖြစ်လို့ pristine held-out evaluation မဟုတ်ပါ။</p>
<p>တကယ်ရှိသော detection pairs တွေကို frame gap 1/2/4/8/16/32 နဲ့ယူထားပါတယ်။ လူတူ detection နှစ်ဖက်လုံး ရှိမှ positive pair ရပါတယ်။ အဲဒီ target frame ထဲက အခြားလူတွေထဲမှာ cosine အရ အဆင်တူဆုံးလူကို hard negative၊ အခြားလူတစ်ယောက်ကို random negative အဖြစ်ယူပါတယ်။ GT နဲ့ IoU≥0.5 တစ်ဦးတည်းကိုသာ ချိတ်နိုင်တဲ့ detections ကို လက်ခံပြီး ambiguous/ignore boxes ဖယ်ထားပါတယ်။</p>
<p><b>ဒါကြောင့် detection လုံးဝမရှိတဲ့ FN ကို ဒီစမ်းသပ်မှုက မဖြေရှင်းပါဘူး။</b> Hard negative ကို cosine နဲ့ရွေးထားလို့ comparison ဟာ ရည်ရွယ်ချက်ရှိရှိ ခက်ခဲတဲ့ sample distribution ပေါ်မှာ ဖြစ်ပါတယ်။ Same/different အချိုးကို ဖန်တီးထားတာဖြစ်ပြီး actual tracking prevalence မဟုတ်ပါ။</p></section>
<section><h2>၄။ Test results — threshold ကို validation နဲ့သာ ရွေးထားသည်</h2>{table}<p>MLP 3 seeds mean ± sample SD: {meantext}။ SD က confidence interval မဟုတ်ပါ။</p><img src="comparison.png"><p>အရင် report ထဲက IDF1 23.xx နဲ့ ဒီ F1 ကို မနှိုင်းပါနဲ့။ ဒီ F1 က same-person binary classification F1 ဖြစ်ပြီး IDF1 မဟုတ်ပါ။ ဒီမှာ FP ဆိုတာ လူမတူ pair ကို လူတူလို့ပြောခြင်း ဖြစ်ပြီး tracking FP boxes မဟုတ်ပါ။</p></section>
<section><h2>၅။ လူအများကြားက လူမှန်ကို ရွေးနိုင်သလား?</h2>{ranking}<p>Query တစ်ခုစီမှာ လူမှန် detection ရှိပြီးသား target frame ရဲ့ reliably labelled candidates အားလုံးထဲက ရွေးပါတယ်။ Top-1 က score အမြင့်ဆုံးလူ မှန်သလား၊ MRR က လူမှန် ဘယ်အဆင့်ရသလဲကို တိုင်းပါတယ်။ ဒါက candidate-present conditional test ဖြစ်ပြီး လူမှန်မရှိတဲ့ no-match test မဟုတ်ပါ။</p></section>
<section><h2>၆။ ပုံနမူနာ — correct နဲ့ failure နှစ်မျိုးလုံး</h2><p>Seed 20261201 ကို ကြိုသတ်မှတ်ထားသလို သုံးပြီး category တစ်ခုစီရဲ့ ပထမဆုံး case ကိုသာ ပြထားပါတယ်။ Test results ကိုမြင်ပြီးနောက် explanation အတွက်ရွေးထားသော examples ဖြစ်ပါတယ်။ GT IDs က ပုံရှင်းပြဖို့သာပါပြီး network input မဟုတ်ပါ။</p><img src="examples.jpg"></section>
<section><h2>၇။ Training curve</h2><img src="learning.png"><p>Max100epochs၊ validation BCE မတိုးတက်တာ 12 epochs ဆက်ဖြစ်ရင် ရပ်ပါတယ်။ Checkpoint ကို validation BCE အနည်းဆုံးနဲ့ ရွေးပြီး test result ကြည့်ပြီး seed/checkpoint မရွေးပါဘူး။</p></section>
<section><h2>၈။ နောက်လုပ်ရမည့်အဆင့်</h2><p>ဒီရလဒ်က person identity ကို feature ကနေ ခွဲနိုင်သလား ဆိုတဲ့အဆင့်ပါ။ ကောင်းလာရင်လည်း actual lost-track candidate distribution ပေါ်မှာ unknown sources၊ background boxes၊ လူမှန်မရှိသော cases ကို သီးခြားစမ်းရပါမယ်။ ပြီးမှ tracker ထဲတွင် duplicate-output eligibility check နဲ့ no-match ဆုံးဖြတ်ချက်ကို တွဲစမ်းပါမယ်။ Same-person score မြင့်တာနဲ့ recovery လုပ်သင့်တာ အမြဲတူမနေပါဘူး။</p></section>
<section><h2>Professor ကို ရိုးရိုးပြောရန် — 한국어</h2><p>이번에는 복구 여부와 사람의 동일성 판단을 분리했습니다. 고정한 YOLOv8n의 두 사람 특징을 입력으로 받아, 같은 사람인지 다른 사람인지 판단하는 작은 MLP를 직접 학습했습니다. 은닉층에는 ReLU를 사용하고, 출력에는 sigmoid를 사용했습니다. BCE 손실을 역전파해서 MLP 가중치만 업데이트했습니다. 학습과 검증, 평가 장면을 나누고 cosine similarity와 비교했습니다. 다만 이것은 검출이 있는 경우의 동일인 판단 실험이므로, ID switch가 줄었다고 바로 말할 수는 없습니다. 실제 추적에 넣기 전에 no-match와 중복 복구 문제를 따로 확인하겠습니다.</p></section>
<p><a href="metrics.csv">All pair metrics</a> · <a href="buckets.csv">Gap / hard-negative metrics</a> · <a href="ranking.csv">Ranking</a> · <a href="checks.json">Checks</a> · <a href="plan.json">Protocol</a></p></html>'''
    (OUT/'report_my.html').write_text(text)
    r.save('mean_metrics.json',means)
    files=list(HERE.glob('*.py'))+list(OUT.glob('*.json'))+list(OUT.glob('*.csv'))+list(OUT.glob('*.png'))+list(OUT.glob('*.jpg'))+list(OUT.glob('*.html'))+list(OUT.glob('*.pt'))+list(OUT.glob('*.npz'))+[HERE/'README.md']
    r.save('delivery_checks.json',dict(hashes={str(f.relative_to(HERE)):r.p.digest(f) for f in files if f.name!='delivery_checks.json'},report_complete=True))
    print(OUT/'report_my.html')
if __name__=='__main__':main()

"""Burmese loss-balance report with honest selected-vs-control comparisons."""
import config_balance as c
import os,json,csv
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/balance_v9_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from eval_utils import typed

def read(path):return list(csv.DictReader(path.open()))
def table(records,keys):
    text='<table><tr>'+''.join(f'<th>{k}</th>' for k in keys)+'</tr>'
    for row in records:text+='<tr>'+''.join('<td>'+(f'{row[k]:.4f}' if isinstance(row[k],float) else str(row[k]))+'</td>' for k in keys)+'</tr>'
    return text+'</table>'
def main():
    vals=[typed(r) for r in read(c.OUT/'tracking/validation/combined_metrics.csv')]
    evaluation=[typed(r) for r in read(c.OUT/'tracking/evaluation/combined_metrics.csv')]
    choices=[json.loads((c.OUT/'selection'/f'{seed}.json').read_text()) for seed in c.SEEDS]
    summaries=[]
    for w in c.WEIGHTS:
        metric=[next(r for r in vals if r['variant']==f's{seed}_l{w:03d}_a100') for seed in c.SEEDS]
        off=[next(r for r in vals if r['variant']==f's{seed}_l{w:03d}_a000') for seed in c.SEEDS]
        loss=[]
        for seed in c.SEEDS:
            if w==10:
                row=next(r for r in read(c.prior.folder(seed)/'epochs.csv') if int(r['epoch'])==4)
                loss.append({k:float(row[k]) for k in ['validation_detection','validation_motion','endpoint_RMSE']})
            else:loss.append(json.loads((c.folder(seed,w)/'summary.json').read_text())['final_validation'])
        row=dict(weight=w)
        for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
            row[key]=float(np.mean([a[key] for a in metric]));row[key+'_SD']=float(np.std([a[key] for a in metric],ddof=1));row[key+'_motion_off']=float(np.mean([a[key] for a in off]))
        for key in ['validation_detection','validation_motion','endpoint_RMSE']:row[key]=float(np.mean([a[key] for a in loss]))
        summaries.append(row)
    c.write(c.OUT/'validation_summary.csv',summaries)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,key in zip(axes.flat,['IDF1','HOTA','IDSW','FP']):
        values=[r[key] for r in summaries];sd=[r[key+'_SD'] for r in summaries]
        ax.bar(['λ=1','λ=10','λ=100'],values,yerr=sd,capsize=5,color=['#15988a','#82909e','#795db9'])
        ax.set_title(key+(' ↑' if key in ['IDF1','HOTA'] else ' ↓'));ax.spines[['top','right']].set_visible(False)
        maximum=max(v+d for v,d in zip(values,sd));ax.set_ylim(0,maximum*1.16)
        for i,v in enumerate(values):ax.text(i,v+sd[i]+maximum*.025,f'{v:.3f}',ha='center')
    fig.suptitle('Same own joint model, data, epoch4 and LR | change motion-loss weight only\nValidation636frames;3-seed mean ± sample SD; no significance claim')
    fig.savefig(c.OUT/'loss_comparison.png',dpi=160);plt.close(fig)
    evalrows=[];paired=[]
    for choice in choices:
        seed,w=choice['seed'],choice['weight']
        for label,weight in [('lambda10_control',10),('validation_selected',w)]:
            for a in [0,100]:
                r=next(r for r in evaluation if r['variant']==f's{seed}_l{weight:03d}_a{a:03d}')
                evalrows.append(dict(seed=seed,group=label,weight=weight,motion='on' if a else 'off',**r))
        ctrl=next(r for r in evalrows if r['seed']==seed and r['group']=='lambda10_control' and r['motion']=='on')
        chosen=next(r for r in evalrows if r['seed']==seed and r['group']=='validation_selected' and r['motion']=='on')
        off=next(r for r in evalrows if r['seed']==seed and r['group']=='validation_selected' and r['motion']=='off')
        paired.append(dict(seed=seed,selected_weight=w,**{k+'_selected_minus_control':chosen[k]-ctrl[k] for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']},
            **{k+'_motion_on_minus_off':chosen[k]-off[k] for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']}))
    c.write(c.OUT/'evaluation_selected.csv',evalrows);c.write(c.OUT/'paired_deltas.csv',paired)
    means=[]
    for group in ['lambda10_control','validation_selected']:
        for motion in ['off','on']:
            a=[r for r in evalrows if r['group']==group and r['motion']==motion];row=dict(group=group,motion=motion)
            for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']:row[k]=float(np.mean([r[k] for r in a]));row[k+'_SD']=float(np.std([r[k] for r in a],ddof=1))
            means.append(row)
    c.write(c.OUT/'evaluation_means.csv',means)
    ctrl=next(r for r in means if r['group']=='lambda10_control' and r['motion']=='on')
    chosen=next(r for r in means if r['group']=='validation_selected' and r['motion']=='on')
    off=next(r for r in means if r['group']=='validation_selected' and r['motion']=='off')
    best=max(summaries,key=lambda r:r['IDF1'])['weight'];noncontrol=sum(r['weight']!=10 for r in choices)
    conclusion=('Validation-selected loss policyက evaluationမှာ mean IDF1နဲ့HOTAနှစ်ခုလုံး controlထက် တက်ပါတယ်။ Tradeoffsနဲ့seedအလိုက်ရလဒ်ကိုပါ ကြည့်ရပါမယ်။' if chosen['IDF1']>ctrl['IDF1'] and chosen['HOTA']>ctrl['HOTA'] else 'Validation-selected loss policyက evaluationမှာ IDF1နဲ့HOTAနှစ်ခုလုံး controlထက် တိုးတက်ကြောင်း မပြနိုင်သေးပါ။')
    selection_rows=[dict(seed=r['seed'],weight=r['weight'],validation_IDF1=r['validation_metrics']['IDF1'],validation_HOTA=r['validation_metrics']['HOTA']) for r in choices]
    c.save(c.OUT/'summary.json',dict(validation=summaries,selected=choices,evaluation_means=means,selected_noncontrol_seeds=noncontrol,
        delta_IDF1=chosen['IDF1']-ctrl['IDF1'],delta_HOTA=chosen['HOTA']-ctrl['HOTA'],motion_only_delta_IDF1=chosen['IDF1']-off['IDF1']))
    gradient=read(c.OUT/'gradient_diagnostics.csv')
    text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><title>Joint model loss balance</title><style>body{{font-family:Arial,"Myanmar Sangam MN",sans-serif;max-width:1120px;margin:auto;padding:30px;background:#f4f2f8;color:#29243e;line-height:1.95}}section{{background:white;padding:26px;border-radius:17px;margin:22px 0}}h1,h2{{color:#59428c}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.box{{background:#eeebfa;border-radius:12px;padding:18px}}</style>
<h1>Detectionနဲ့ Motion Loss ကို ဘယ်လို အလေးပေးသင့်သလဲ?</h1><p>2026-12-01 • ကိုယ်ပိုင် shared YOLOv8 + Motion MLP • λ=1 /10 /100 • Epoch4 တူညီစွာ</p>
<section><h2>၁။ ဒီ experimentရဲ့မေးခွန်း</h2><p>အရင် epoch sweepမှာ epochsများတာတစ်ခုတည်းက trackingကို မကောင်းစေခဲ့ပါ။ ဒီတစ်ခါ <b>modelနဲ့dataမပြောင်းဘဲ motion lossအလေးပေးမှု</b> ကိုသာ ပြောင်းပါတယ်။ λ=1နဲ့100ကို seedသုံးခုစီ trainအသစ်လုပ်ပြီး λ=10ကို တူညီတဲ့ deterministic V8 epoch4 trained checkpoints သုံးခုအဖြစ် ပြန်သုံးပါတယ်။ <b>6new joint runs၊5,760new optimizer updates +3reused trained controls</b> ဖြစ်ပါတယ်။</p><div class="box">{conclusion}</div></section>
<section><h2>၂။ Equationကို အလွယ်ရှင်းရန်</h2><p><b>Ltotal = Ldetection + λ × Lmotion</b><br>Lmotion = SmoothL1(δ,target) +0.01 mean(δ²)</p><p>λ=1ဆို motion errorကို 1ဆအလေးပေး၊ λ=10ဆို10ဆ၊ λ=100ဆို100ဆ ပါ။ ဥပမာ Ldet=4၊Lmotion=.04ဆို totalတွေက4.04 /4.4 /8ဖြစ်ပါတယ်။ ဒါက <b>loss scaleရှင်းပြတဲ့ဥပမာ</b> ဖြစ်ပြီး တိုင်းထားတဲ့အမှန်ရလဒ်မဟုတ်ပါ။</p><p><b>λ က detection confidence threshold မဟုတ်ပါ။</b> Inferenceမှာ thresholdsနဲ့α=1ကို မပြောင်းထားပါ။ λက training gradientတွေကိုသာ ပြောင်းစေပါတယ်။ Total objectiveရဲ့နံပါတ်ကို λမတူတဲ့ modelsအချင်းချင်းတိုက်ရိုက်နှိုင်းပြီး ကောင်း/ဆိုးမဆုံးဖြတ်ပါ။ Component losses၊ motion RMSEနဲ့ tracking metricsကို တူညီတဲ့ scaleပေါ်မှာ နှိုင်းပါတယ်။</p></section>
<section><h2>၃။ ကိုယ်ပိုင် neural modelက ဘာလဲ?</h2><p>Previous/current images → <b>shared trainable YOLOv8 backbone+neck</b> → Detection Head နဲ့ own Motion Head ဖြစ်ပါတယ်။ Motion Headက previous/current/difference ROI-mean features192နဲ့ causal KF context18ကိုယူပြီး <b>210→64ReLU→32ReLU→2</b>၊ outputδ=.25tanhဖြစ်ပါတယ်။ Head parameters16,034ပါ။ Backbone/Neck/Detectနဲ့motion headကို joint backpropagationလုပ်ပါတယ်။ Fixed DFLနဲ့BN running statisticsကိုသာ ထိန်းထားပါတယ်။</p><p>δက same-person probability မဟုတ်ပါ။ Kalmanခန့်မှန်း centreကို ဘယ်လောက်ပြင်ရမလဲဆိုတဲ့ x/y correctionဖြစ်ပါတယ်။ NMS/Hungarian/lifecycleက autograd graphအပြင်မှာရှိပါတယ်။</p></section>
<section><h2>၄။ တူညီအောင် ဘာတွေထိန်းထားသလဲ?</h2><p>Epoch4၊ same warm initialization၊ per-seedshuffle၊ architecture၊ data/targets၊ detector lr1e−5/head lr1e−4၊AdamW၊clip10၊single-thread deterministic setting အားလုံးတူပါတယ်။ λ=10training mathက V8သုံးstepsနဲ့ bit-for-bit တူကြောင်း စစ်ထားပါတယ်။ Epoch4က အရင် development validationမှာ IDF1ကောင်းခဲ့လို့ ဒီ sweepမစခင်ရွေးထားတာပါ။</p><p>Train240pairs/2455transitions:04/05/11။ Validation56pairs/206targetsနဲ့full636trackingframes:09/13။ Evaluationfull625frames:02/10။ Gap1/2/4/8က simulated no-update gapsဖြစ်ပြီး natural occlusion dataset မဟုတ်ပါ။ Scenesအားလုံးကို အရင်ကကြည့်ထားပြီးသားဖြစ်လို့ independent generalization claimမလုပ်ပါ။</p></section>
<section><h2>၅။ Validationရလဒ် — seedသုံးခု ပျမ်းမျှ</h2>{table(summaries,['weight','validation_detection','endpoint_RMSE','IDF1','HOTA','IDSW','FP','FN'])}<img src="loss_comparison.png"><p>Mean validation IDF1အမြင့်ဆုံး λ=<b>{best}</b> ဖြစ်ပါတယ်။ Error barsက seedသုံးခု sampleSDဖြစ်ပြီး confidence interval/significance testမဟုတ်ပါ။</p></section>
<section><h2>၆။ Evaluationမစခင် ဘယ် λရွေးထားသလဲ?</h2>{table(selection_rows,['seed','weight','validation_IDF1','validation_HOTA'])}<p>Seedတစ်ခုချင်းအတွက် validation IDF1→HOTA→fewerIDSW အစဉ်နဲ့ရွေးပါတယ်။ Tieဖြစ်ရင်λ10ကိုဦးစားပေးပါတယ်။ Choicesအားလုံးကို hashနဲ့freezeလုပ်ပြီးမှ evaluationစပါတယ်။ λ10မဟုတ်သော weightရွေးထားတာ <b>{noncontrol}/3</b> ဖြစ်ပါတယ်။ Evaluationပေါ်မှာ weightsအားလုံးစမ်းပြီး အကောင်းဆုံးကိုရွေးမထားပါ။</p></section>
<section><h2>၇။ Evaluationမှာ တကယ်ကောင်းလာသလား?</h2>{table(means,['group','motion','IDF1','HOTA','IDSW','FP','FN','Frag'])}<p><b>Loss-weight selectionအကျိုး:</b> λ10motion-on → selectedmotion-on mean IDF1 {ctrl['IDF1']:.3f} → {chosen['IDF1']:.3f}၊HOTA {ctrl['HOTA']:.3f} → {chosen['HOTA']:.3f} ဖြစ်ပါတယ်။</p><p><b>Motion moduleကိုယ်တိုင်ရဲ့အကျိုး:</b> selectedmodelမှာ motion off→on IDF1 {off['IDF1']:.3f} → {chosen['IDF1']:.3f} ဖြစ်ပါတယ်။ ဒီမှာ selectedmodelရဲ့ motionဖွင့်ထားသော mean IDF1က motionပိတ်ထားတာထက် နည်းနေပါတယ်။ ဒါကြောင့် controlနဲ့နှိုင်းတဲ့ small IDF1gainကို motion moduleရဲ့အကျိုးလို့ မဆိုနိုင်ပါ။ Modelနှစ်ခုရဲ့ detectorweightsလည်းကွာနေလို့ အဲဒီသက်ရောက်မှုကိုပါ ခွဲကြည့်ဖို့လိုပါတယ်။ Modelတစ်ခုအတွင်း on/offကို detectionsအတူတူပေးထားပါတယ်။ Weightမတူတဲ့ modelsအကြားတော့ detectorweightsပြောင်းလို့ detectionsမတူနိုင်ပါ။</p>{table(evalrows,['seed','group','weight','motion','IDF1','HOTA','IDSW','FP','FN'])}</section>
<section><h2>၈။ Gradient diagnostic</h2>{table(gradient,['weight','detection_shared_grad_norm','weighted_motion_shared_grad_norm','motion_to_detection_norm_ratio','shared_gradient_cosine'])}<p>ဒါက seedပထမတစ်ခုရဲ့ trainedcheckpointတစ်ခုစီကို <b>တူညီသောtraining batchတစ်ခု</b> ပေါ်မှာ ခွဲစစ်ထားတာဖြစ်ပြီး weightsမပြင်ပါ။ Normတွေက clippingမလုပ်ခင်ဖြစ်ပါတယ်။ Motion/detection ratioက sharedlayersပေါ်မှာ gradientအရွယ်အစားဘယ်လောက်ကွာသလဲကိုပြပါတယ်။ Cosineအနုတ်ဆို အဲဒီbatchမှာ directionကွာနိုင်တာကိုပြပေမယ့် dataအားလုံးမှာ conflictရှိတယ်လို့ မဆိုပါ။ λကmotion derivativeကို တကယ်scaleလုပ်ကြောင်းလည်း fixedweightsမှာစစ်ထားပါတယ်။</p></section>
<section><h2>၉။ ဘာကို မစမ်းရသေးသလဲ?</h2><p>ဒီ experimentက <b>loss weightတစ်ခုတည်း</b> ကို စမ်းတာပါ။ Newtargets၊natural occlusiondata၊same-person auxiliaryloss၊recoveryeligibility rulesကို မပြောင်းထားပါ။ δbound25%ကြောင့်ပြင်မရသော targets၊detectionမရှိခြင်း၊လူချင်းဖြတ်ခြင်းတို့ကို λတိုးရုံနဲ့ ဖြေရှင်းနိုင်မယ်လို့ မယူဆရပါ။ နောက်အဆင့်မှာ real lost-track failure casesနဲ့ same-person/different-person supervisionကို သက်ဆိုင်ရာ shared featuresပေါ်မှာ သင်ပေးမယ့် targetကို စမ်းသင့်ပါတယ်။ ဒါက နောက်စမ်းသပ်မည့်အယူအဆသာဖြစ်ပြီး ယခု runမှာ မလုပ်ရသေးပါ။</p><p>Identitymetricမှာ V8ကစစ်ထားတဲ့ explicit outputallocation fixကို သုံးထားပြီး method/sceneတိုင်းရဲ့IDTP/IDFP/IDFNကို independentmaximum-overlap oracleနဲ့ စစ်ပါတယ်။ Complete-sequence metricsဖြစ်ပြီး chunkပျမ်းမျှမယူပါ။</p></section>
<section><h2>၁၀။ Professor ကို ရှင်းပြရန်</h2><p>이번에는 제가 만든 공유 YOLOv8와 motion head의 구조, 데이터, 학습률, epoch를 고정하고 motion loss의 가중치만 1,10,100으로 바꿨습니다. 검출 손실과 움직임 손실을 함께 역전파했고, YOLO의 공유 계층도 업데이트했습니다. 기존 가중치10의 epoch4 checkpoint는 같은 조건이므로 control로 재사용하고,1과100은 세 seed씩 새로 학습했습니다. 검증에서 각 seed의 가중치를 선택한 뒤 선택을 고정하고 평가했습니다. 같은 모델에서 motion을 켠 경우와 끈 경우도 비교해서, 개선이 검출 변화에서 오는지 motion 보정에서 오는지 나누어 확인했습니다.</p></section>
<p><a href="validation_summary.csv">Validation summary</a> · <a href="evaluation_selected.csv">Selected evaluation</a> · <a href="paired_deltas.csv">Paired differences</a> · <a href="gradient_diagnostics.csv">Gradients</a> · <a href="verification.json">Verification</a> · <a href="plan.json">Protocol</a></p></html>'''
    (c.OUT/'report_my.html').write_text(text)
    files=list(c.HERE.glob('*.py'))+list(c.OUT.glob('*.json'))+list(c.OUT.glob('*.csv'))+list(c.OUT.glob('*.png'))+list(c.OUT.glob('*.html'))
    if (c.HERE/'README.md').exists():files.append(c.HERE/'README.md')
    c.save(c.OUT/'delivery_checks.json',dict(hashes={str(p.relative_to(c.HERE)):c.digest(p) for p in files if p.name!='delivery_checks.json'}))
    print(c.OUT/'report_my.html')
if __name__=='__main__':main()

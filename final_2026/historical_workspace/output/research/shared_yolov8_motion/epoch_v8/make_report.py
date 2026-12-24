"""Epoch-duration results with Burmese explanation and explicit scope limits."""
import study as s
import os,json,csv
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/epoch_v8_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from eval_utils import typed

def read(path):return list(csv.DictReader(path.open()))
def main():
    validation=[typed(r) for r in read(s.OUT/'tracking/validation/combined_metrics.csv')]
    evaluation=[typed(r) for r in read(s.OUT/'tracking/evaluation/combined_metrics.csv')]
    histories={seed:read(s.folder(seed)/'epochs.csv') for seed in s.SEEDS}
    choices=[json.loads((s.OUT/'selection'/f'{seed}.json').read_text()) for seed in s.SEEDS]
    ref=next(r for r in validation if r['variant']=='epoch0_reference')
    curve=[];paired=[]
    for epoch in s.EPOCHS:
        on=[next(r for r in validation if r['variant']==f's{seed}_e{epoch:03d}_a100') for seed in s.SEEDS]
        off=[next(r for r in validation if r['variant']==f's{seed}_e{epoch:03d}_a000') for seed in s.SEEDS]
        loss=[next(r for r in histories[seed] if int(r['epoch'])==epoch) for seed in s.SEEDS]
        row=dict(epoch=epoch)
        for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
            row[key]=float(np.mean([r[key] for r in on]));row[key+'_SD']=float(np.std([r[key] for r in on],ddof=1));row[key+'_motion_off']=float(np.mean([r[key] for r in off]))
        for key in ['validation_joint','validation_detection','validation_motion','endpoint_RMSE']:
            row[key]=float(np.mean([float(r[key]) for r in loss]));row[key+'_SD']=float(np.std([float(r[key]) for r in loss],ddof=1))
        curve.append(row)
        for seed,a,b in zip(s.SEEDS,on,off):paired.append(dict(seed=seed,epoch=epoch,**{key+'_delta':a[key]-b[key] for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']}))
    s.write(s.OUT/'epoch_validation_summary.csv',curve);s.write(s.OUT/'validation_paired_motion_deltas.csv',paired)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,key,title in zip(axes.flat,['validation_detection','endpoint_RMSE','IDF1','HOTA'],['Validation detection loss ↓','Validation motion endpoint RMSE ↓','Full validation IDF1 ↑','Full validation HOTA ↑']):
        x=np.array(s.EPOCHS);y=np.array([r[key] for r in curve]);sd=np.array([r[key+'_SD'] for r in curve])
        ax.errorbar(x,y,yerr=sd,color='#765ab5',marker='o',capsize=4,label='Motion on; mean ± SD')
        if key in ['IDF1','HOTA']:
            ax.plot(x,[r[key+'_motion_off'] for r in curve],color='#159486',marker='s',ls='--',label='Same checkpoint: motion off')
            ax.axhline(ref[key],color='#ac566c',ls=':',label='Epoch0 reference')
        else:
            initial=np.mean([float(histories[seed][0][key]) for seed in s.SEEDS]);ax.axhline(initial,color='#ac566c',ls=':',label='Epoch0')
        ax.set_title(title);ax.set_xlabel('Epoch');ax.set_xticks(s.EPOCHS);ax.legend(fontsize=8);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fixed model/data/LR/loss | deterministic 1-thread epoch sweep\nThree-seed means ± sample SD; validation only; no test-epoch sweep')
    fig.savefig(s.OUT/'epoch_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for seed in s.SEEDS:
        h=histories[seed];x=[int(r['epoch']) for r in h]
        for ax,key,trainkey in [(axes[0],'validation_detection','train_detection'),(axes[1],'validation_motion','train_motion')]:
            line=ax.plot(x,[float(r[key]) for r in h],label=f'{seed} validation')[0]
            ax.plot(x[1:],[float(r[trainkey]) for r in h[1:]],ls='--',color=line.get_color(),label=f'{seed} train')
            ax.set_xlabel('Epoch');ax.set_title(key.replace('validation_','')+' loss');ax.legend(fontsize=7)
    fig.savefig(s.OUT/'learning.png',dpi=160);plt.close(fig)
    evalrows=[];deltas=[]
    for c in choices:
        seed,epoch=c['seed'],c['epoch']
        on=next(r for r in evaluation if r['variant']==f's{seed}_e{epoch:03d}_a100')
        off=next(r for r in evaluation if r['variant']==f's{seed}_e{epoch:03d}_a000')
        for mode,a in [('off',off),('on',on)]:evalrows.append(dict(seed=seed,selected_epoch=epoch,motion=mode,**a))
        deltas.append(dict(seed=seed,selected_epoch=epoch,**{k+'_delta':on[k]-off[k] for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']}))
    s.write(s.OUT/'selected_evaluation.csv',evalrows);s.write(s.OUT/'evaluation_paired_deltas.csv',deltas)
    means=[]
    for mode in ['off','on']:
        a=[r for r in evalrows if r['motion']==mode];row=dict(motion=mode)
        for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
            row[key]=float(np.mean([r[key] for r in a]));row[key+'_SD']=float(np.std([r[key] for r in a],ddof=1))
        means.append(row)
    s.write(s.OUT/'evaluation_means.csv',means)
    def table(records,keys,labels=None):
        head=labels or keys
        text='<table><tr>'+''.join('<th>'+v+'</th>' for v in head)+'</tr>'
        for row in records:
            text+='<tr>'+''.join('<td>'+(f'{row[k]:.4f}' if isinstance(row[k],float) else str(row[k]))+'</td>' for k in keys)+'</tr>'
        return text+'</table>'
    selections=[]
    for c in choices:
        seed=c['seed'];bestloss=min(histories[seed],key=lambda r:float(r['validation_joint']));bestrmse=min(histories[seed],key=lambda r:float(r['endpoint_RMSE']))
        selections.append(dict(seed=seed,tracking_selected_epoch=c['epoch'],best_joint_loss_epoch=bestloss['epoch'],best_motion_RMSE_epoch=bestrmse['epoch'],beats_epoch0_validation=c['beats_epoch0_validation']))
    s.write(s.OUT/'selection_comparison.csv',selections)
    bestepoch=max(curve,key=lambda r:(r['IDF1'],r['HOTA'],-r['IDSW'],-r['epoch']))['epoch']
    early,late=curve[0],curve[-1]
    summary=dict(best_mean_validation_epoch=bestepoch,epoch1=early,epoch12=late,selected=choices,evaluation_means=means,
        later_epoch_mean_IDF1_delta=late['IDF1']-early['IDF1'],later_epoch_mean_HOTA_delta=late['HOTA']-early['HOTA'])
    s.save(s.OUT/'summary.json',summary)
    arch='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 180"><style>text{font:17px Arial;fill:#28223d}rect{fill:#eeebfa;stroke:#7964ad;stroke-width:2}</style><rect x="5" y="35" width="255" height="90" rx="12"/><text x="130" y="70" text-anchor="middle">Same shared YOLOv8</text><text x="130" y="100" text-anchor="middle">+ own Motion MLP</text><text x="285" y="85">→</text><rect x="325" y="35" width="245" height="90" rx="12"/><text x="447" y="70" text-anchor="middle">Epoch 1 / 2 / 4 / 8 / 12</text><text x="447" y="100" text-anchor="middle">No early stopping</text><text x="590" y="85">→</text><rect x="630" y="35" width="265" height="90" rx="12"/><text x="762" y="70" text-anchor="middle">Validation selects epoch</text><text x="762" y="100" text-anchor="middle">Then evaluate that epoch</text></svg>'''
    (s.OUT/'flow.svg').write_text(arch)
    text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><title>Epoch sweep — same own joint model</title><style>body{{font-family:Arial,"Myanmar Sangam MN",sans-serif;max-width:1120px;margin:auto;padding:30px;background:#f4f2f8;color:#2b253e;line-height:1.95}}section{{background:white;padding:26px;border-radius:17px;margin:22px 0}}h1,h2{{color:#5a438c}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.box{{background:#eeebfa;padding:17px;border-radius:12px}}</style>
<h1>Epoch များလာရင် tracking ပိုကောင်းလာသလား?</h1><p>2026-12-01 • V8 fixed-duration study • ကိုယ်ပိုင် shared YOLOv8 + Motion MLP ကိုပဲ ဆက်စမ်းထားခြင်း</p>
<section><h2>၁။ ဘာကိုပြောင်းစမ်းသလဲ?</h2><img src="flow.svg"><p>ဒီ sweep အတွင်း model၊ data၊ learning rate၊ loss weight၊ runtime settings မပြောင်းဘဲ <b>training duration ကိုပဲ</b> ပြောင်းပါတယ်။ Seedသုံးခုလုံးကို epoch12အထိ train ပြီး epoch1/2/4/8/12မှာ model weights သိမ်းပါတယ်။ Early stopping မလုပ်ပါဘူး။ စုစုပေါင်း 36 seed-epochs၊ <b>8,640 optimizer updates</b> ဖြစ်ပါတယ်။</p><p>Model က V7 ရဲ့ shared trainable YOLOv8n + temporal Motion Head16,034parameters ဖြစ်ပါတယ်။ Ltotal=Ldet+10Lmotion၊ detector lr1e−5 / head lr1e−4၊ batch image-pairတစ်ခု၊ BN running stats frozen ပါ။ Motion head က same-person score မဟုတ်ဘဲ KF centre correction ကို ခန့်မှန်းပါတယ်။</p></section>
<section><h2>၂။ Reproducibility ကို ဘယ်လိုစစ်သလဲ?</h2><p>ပထမ4-thread attemptမှာ initialization weights အတိအကျတူပေမယ့် V7ရဲ့ trained weights ကို bit-for-bit ပြန်မရလို့ ရပ်ထားပါတယ်။ အကြောင်းရင်းကို မသတ်မှတ်နိုင်သေးပါ။ အဲဒီ attemptကို <code>initial_prefix_check</code> မှာ သိမ်းထားပြီး နောက်ဆုံး sweep ရလဒ်နဲ့ မရောထားပါ။</p><p>နောက်ဆုံး runမှာ <b>single-thread + deterministic algorithms</b> ကို train/inference အားလုံးမှာ သတ်မှတ်ထားပါတယ်။ Training3stepsကို နှစ်ခါပြန်လုပ်ပြီး weights တူကြောင်း၊ သီးခြား fresh process မှာလည်း အဲဒီ3steps တူကြောင်း စစ်ထားပါတယ်။ ဒါကြောင့် V7အဟောင်းနဲ့နှိုင်းရင် runtime pinningလည်း ပြောင်းထားတာကို သတိထားပါ။ Epochအကျိုးကို <b>ဒီ run အတွင်း checkpoints အချင်းချင်း</b> နဲ့သာ နှိုင်းပါတယ်။</p><div class="box"><b>Identity metric allocation audit:</b> ဒီ environment Python3.14.3 / NumPy1.26.4မှာ large-array a+b က aကိုပါ ပြောင်းသွားတာကို ပြန်ထုတ်စမ်းနိုင်ခဲ့ပါတယ်။ Native Identity metricရဲ့ FN matrixထိခိုက်ပြီး late-epochတချို့မှာ IDTPအနုတ် ဖြစ်ခဲ့ပါတယ်။ Cost matrixကို explicit outputအသစ်ထဲတွက်အောင် ပြင်ပြီး scene/methodတိုင်းရဲ့ IDTP/IDFP/IDFNကို independent maximum-overlap assignmentနဲ့ တူကြောင်း စစ်ထားပါတယ်။ CLEAR/HOTAနဲ့ training weights မပြောင်းပါ။ မူလမှားနေတဲ့ metricsကို metric_audit_before_fixမှာ သိမ်းထားပါတယ်။ Corrected validationနဲ့ ပြန်ရွေးပြီးနောက် selected epochs သုံးခုလုံး မပြောင်းပါ။ ယခင် experimentsအားလုံးရဲ့ identity metricsကိုတော့ auditမလုပ်ရသေးပါ။</div></section>
<section><h2>၃။ Data နဲ့ ရွေးချယ်ခြင်း</h2><p>Train MOT17-04/05/11:240pairs / 2,455transitions။ Validation09/13:56pairs /206targetsအတွက် loss/RMSE၊ trackingအတွက် full636frames။ Evaluation02/10:full625frames။ Gaps1/2/4/8က simulated no-update gaps ဖြစ်ပြီး natural occlusion casesအစု မဟုတ်ပါ။ Scenesတွေအားလုံးကို ယခင်သုတေသနမှာ စစ်ပြီးသားဖြစ်လို့ pristine held-out claim မလုပ်ပါ။</p><p>Seedတစ်ခုချင်းအတွက် trained epochs1/2/4/8/12ထဲက <b>motion on, α=1</b> validation IDF1 → HOTA → fewerIDSW → earlier epoch အစဉ်နဲ့ ရွေးပါတယ်။ αကို မပြောင်းရွေးပါ။ Epoch0က referenceသာဖြစ်ပြီး trained modelအဖြစ် မရွေးပါ။ Trained selectionက epoch0ထက် မကောင်းရင်လည်း ထင်ရှားစွာ ဖော်ပြပါတယ်။</p><p>Evaluation scenesကို epochsအားလုံးနဲ့ မစမ်းပါဘူး။ <b>Validationရွေးထားသော trained checkpointတစ်ခုစီကိုပဲ</b> motion on/offနှစ်မျိုး စမ်းပါတယ်။ Choicesသုံးခုလုံးကို hashနဲ့ထိန်းပြီးမှ evaluationစပါတယ်။</p></section>
<section><h2>၄။ Epoch တစ်ခုချင်းရဲ့ validation result</h2><p>အောက်ကတန်ဖိုးတွေက seedသုံးခု ပျမ်းမျှပါ။ IDF1/HOTAကို complete sequenceနဲ့တွက်ပါတယ်၊ frame chunksပျမ်းမျှ မယူပါ။ Plot error barsက sample SDဖြစ်ပြီး confidence intervals မဟုတ်ပါ။</p>{table(curve,['epoch','validation_detection','endpoint_RMSE','IDF1','HOTA','IDSW','FP','FN'])}<img src="epoch_comparison.png"><div class="box">Mean validation IDF1 အကောင်းဆုံး milestone = <b>epoch {bestepoch}</b>။ Epoch1 →12 မှာ mean IDF1 <b>{early['IDF1']:.3f} → {late['IDF1']:.3f}</b>၊ HOTA <b>{early['HOTA']:.3f} → {late['HOTA']:.3f}</b> ဖြစ်ပါတယ်။ Seedတစ်ခုချင်းရွေးချယ်မှုက ဒီ mean winnerနဲ့ မဖြစ်မနေတူရမယ်လို့ မသတ်မှတ်ထားပါ။</div></section>
<section><h2>၅။ Loss နည်းတာနဲ့ tracking ကောင်းတာ တူသလား?</h2><img src="learning.png">{table(selections,['seed','tracking_selected_epoch','best_joint_loss_epoch','best_motion_RMSE_epoch','beats_epoch0_validation'])}<p>Loss/RMSEကို epochတိုင်းမှတ်ထားပြီး trackingကိုတော့ milestone1/2/4/8/12မှာသာ စမ်းပါတယ်။ Joint lossမှာ detectionနဲ့motionနှစ်ခုလုံးပါပါတယ်။ Motion lossက SmoothL1ဖြစ်ပြီး pairတစ်ခုချင်းအပေါ် ပျမ်းမျှယူထားတာပါ။ RMSEက targetsအားလုံးရဲ့ squared errorနဲ့တွက်ပါတယ်။ အဲဒီနှစ်ခု weightingနဲ့ errorအလေးပေးပုံမတူပါ။ IDF1က identity continuityကိုတိုင်းတာတာဖြစ်လို့ အကောင်းဆုံး epochတူဖို့ မလိုပါ။ Train lossလျော့ပေမယ့် validation lossတက်နေပါက overfittingနဲ့ ကိုက်ညီတဲ့ pattern ဖြစ်နိုင်ပါတယ်။ အဲဒီတစ်ချက်တည်းနဲ့ tracking errorsအားလုံးရဲ့အကြောင်းရင်းလို့ မဆိုပါ။</p></section>
<section><h2>၆။ ရွေးပြီးမှ စမ်းထားသော evaluation result</h2>{table(evalrows,['seed','selected_epoch','motion','IDF1','HOTA','IDSW','FP','FN','Frag'])}<p>တူညီတဲ့ checkpointမှာ motion off/onကို တူညီတဲ့ detection boxesနဲ့ စမ်းထားတာပါ။ Epochမတူတဲ့ modelsအကြားတော့ detector weightsလည်း updateဖြစ်နေတဲ့အတွက် detectionsမတူနိုင်ပါ။</p>{table(means,['motion','IDF1','HOTA','IDSW','FP','FN','Frag'])}<p>အပေါ်က meanတွေမှာ seedသုံးခုလုံးရဲ့ <b>တကယ် trainပြီးသား selected epochs</b> ပါပါတယ်။ ပိုကောင်းတဲ့ test seedတစ်ခုတည်း ရွေးပြထားတာ မဟုတ်ပါ။</p></section>
<section><h2>၇။ အလွယ်ဆုံး နားလည်ရန်</h2><p><b>Epoch12က အကောင်းဆုံး မဟုတ်ပါ။</b> Validation meanမှာ IDF1အတွက် epoch4၊ HOTAအတွက် epoch2 ကောင်းပါတယ်။ Epoch1 →12မှာ FN {early['FN']:.1f} → {late['FN']:.1f} လျော့ပေမယ့် FP {early['FP']:.1f} → {late['FP']:.1f}၊ IDSW {early['IDSW']:.1f} → {late['IDSW']:.1f} တိုးပါတယ်။ လူပိုဖမ်းမိတာနဲ့ IDကိုမှန်မှန်ထိန်းနိုင်တာ မတူပါ။</p><p>Validationရွေးထားတဲ့ epochsသုံးခုကို evaluationလုပ်ရာမှာ motion off → on mean IDF1 <b>{means[0]['IDF1']:.3f} → {means[1]['IDF1']:.3f}</b>၊ HOTA {means[0]['HOTA']:.3f} → {means[1]['HOTA']:.3f}၊ IDSW {means[0]['IDSW']:.2f} → {means[1]['IDSW']:.2f} ဖြစ်ပါတယ်။ ဒီ configurationမှာ trained motionကို ထည့်တာက evaluation matchingကို ပိုကောင်းစေကြောင်း မပြနိုင်သေးပါ။</p><div class="box">နောက်အလုပ်က epochsကို အတင်းတိုးခြင်းထက် shared detection/motion loss balance၊ training-target/data coverageနဲ့ identity-aware matchingကို ခွဲစမ်းခြင်း ဖြစ်သင့်ပါတယ်။ အဲဒီပြင်ဆင်ချက်တွေကို ယခု sweepမှာ မလုပ်ထားပါ။</div></section><section><h2>၈။ သတိထားရမည့်ကန့်သတ်ချက်</h2><p>δ=.25tanh ကြောင့် motion correctionက past box sizeရဲ့25%/axisအတွင်းသာ ပြင်နိုင်ပါတယ်။ Train targets238/2455နဲ့ validation23/206ဟာ ဒီ boundအပြင်ကို ရောက်နေပါတယ်။ Epochတိုးတာက ဒီ output limitကို မပြောင်းနိုင်ပါ။ Same-person identity discrimination၊ detectionမရှိခြင်း၊ လူနှစ်ယောက်ဖြတ်သွားခြင်းတို့ကို motion lossတစ်ခုတည်းက အပြည့်မဖြေရှင်းနိုင်ပါ။</p></section>
<section><h2>၉။ Professor ကို ရှင်းပြရန်</h2><p>이번에는 모델 구조나 학습률을 바꾸지 않고, 학습 횟수의 영향을 따로 확인했습니다. 같은 공유 YOLOv8와 motion head를 세 seed로 12 epoch까지 학습하고, 1, 2, 4, 8, 12 epoch의 checkpoint를 비교했습니다. 조기 종료는 사용하지 않았습니다. 검증에서는 detection loss와 motion 오차뿐 아니라 실제 추적의 IDF1, HOTA, ID switch도 확인했습니다. 평가 장면에서 모든 epoch를 고르지 않고, 검증에서 선택한 checkpoint만 평가했습니다. 첫 재현 확인에서 기존 실행과 비트 단위 일치가 되지 않아, 이번 비교는 단일 thread의 결정적 설정으로 다시 통제했습니다. 따라서 epoch의 효과는 이번 실행 안에서 비교했습니다.</p></section>
<p><a href="epoch_validation_summary.csv">Epoch validation summary</a> · <a href="selection_comparison.csv">Checkpoint selection</a> · <a href="selected_evaluation.csv">Selected evaluation</a> · <a href="evaluation_paired_deltas.csv">Motion contribution</a> · <a href="verification.json">Verification</a> · <a href="plan.json">Protocol</a></p></html>'''
    (s.OUT/'report_my.html').write_text(text)
    files=list(s.HERE.glob('*.py'))+list(s.OUT.glob('*.json'))+list(s.OUT.glob('*.csv'))+list(s.OUT.glob('*.png'))+list(s.OUT.glob('*.svg'))+list(s.OUT.glob('*.html'))
    if (s.HERE/'README.md').exists():files.append(s.HERE/'README.md')
    s.save(s.OUT/'delivery_checks.json',dict(hashes={str(f.relative_to(s.HERE)):s.digest(f) for f in files if f.name!='delivery_checks.json'}))
    print(s.OUT/'report_my.html')
if __name__=='__main__':main()

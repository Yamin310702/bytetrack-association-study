"""Actual joint identity-target results; separate training and matching effects."""
import config_id as c
import json,csv,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/identity_v10_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from eval_utils import typed

def read(path):return list(csv.DictReader(path.open()))
def table(rows,keys):
    t='<table><tr>'+''.join(f'<th>{k}</th>' for k in keys)+'</tr>'
    for r in rows:t+='<tr>'+''.join('<td>'+(f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>'
    return t+'</table>'
def main():
    inventory=json.loads((c.OUT/'data_inventory.json').read_text());choices=[json.loads((c.OUT/'selection'/f'{seed}.json').read_text()) for seed in c.SEEDS]
    metrics=[typed(r) for r in read(c.OUT/'tracking/evaluation/combined_metrics.csv')]
    selections=[];rows=[]
    for choice in choices:
        seed=choice['seed'];gamma=choice['gamma'];selections.append(dict(seed=seed,selected_gamma=gamma,validation_IDF1=choice['validation_metrics']['IDF1'],validation_HOTA=choice['validation_metrics']['HOTA']))
        for group,name in [('data_control',f'data_control_s{seed}_g000'),('identity_training_only',f'identity_s{seed}_g000'),('raw_gamma0.1',f'identity_s{seed}_g010'),('validation_selected',f'identity_s{seed}_g{round(gamma*100):03d}')]:
            metric=next(r for r in metrics if r['variant']==name);rows.append(dict(seed=seed,group=group,**metric))
    c.write(c.OUT/'selected_evaluation.csv',rows);c.write(c.OUT/'selection_summary.csv',selections)
    means=[]
    for group in ['data_control','identity_training_only','raw_gamma0.1','validation_selected']:
        a=[r for r in rows if r['group']==group];m=dict(group=group)
        for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
            m[key]=float(np.mean([r[key] for r in a]));m[key+'_SD']=float(np.std([r[key] for r in a],ddof=1))
        means.append(m)
    c.write(c.OUT/'evaluation_means.csv',means)
    paired=[]
    for seed in c.SEEDS:
        a={group:next(r for r in rows if r['seed']==seed and r['group']==group) for group in ['data_control','identity_training_only','validation_selected']}
        row=dict(seed=seed)
        for key in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
            row[key+'_net']=a['validation_selected'][key]-a['data_control'][key]
            row[key+'_direct_scoring']=a['validation_selected'][key]-a['identity_training_only'][key]
            row[key+'_training_effect']=a['identity_training_only'][key]-a['data_control'][key]
        paired.append(row)
    c.write(c.OUT/'paired_deltas.csv',paired)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,key in zip(axes,['IDF1','HOTA','IDSW']):
        vals=[r[key] for r in means];sd=[r[key+'_SD'] for r in means];top=max(v+d for v,d in zip(vals,sd))
        ax.bar(['Matched\ncontrol','Identity\ntraining only','Identity\nraw γ0.1','Identity\nselected'],vals,yerr=sd,capsize=4,color=['#8492a0','#aea2d4','#6e58ad','#159889'])
        ax.set_title(key+(' ↑' if key!='IDSW' else ' ↓'));ax.set_ylim(0,top*1.18)
        for i,v in enumerate(vals):ax.text(i,v+sd[i]+top*.025,f'{v:.3f}',ha='center',fontsize=9)
    fig.suptitle('Own shared detection + motion + identity model |625-frame development evaluation\nThree-seed mean ± sample SD;control receives identical images and updates')
    fig.savefig(c.OUT/'comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    histories=[]
    for seed in c.SEEDS:
        for arm in c.ARMS:
            a=read(c.folder(arm,seed)/'epochs.csv');histories.extend(dict(seed=seed,arm=arm,**r) for r in a)
            for ax,key in zip(axes,['identity_BCE','endpoint_RMSE']):
                ax.plot([int(r['epoch']) for r in a],[float(r[key]) for r in a],marker='o',color=['#7659b2','#14958b','#c15c7b'][c.SEEDS.index(seed)],ls='--' if arm=='data_control' else '-',label=f"seed{str(seed)[-2:]} {'control' if arm=='data_control' else 'identity'}")
                ax.set_title('Validation '+key);ax.set_xticks([0,1,2]);ax.set_xlabel('epoch');ax.legend(fontsize=6)
    fig.savefig(c.OUT/'learning.png',dpi=160);plt.close(fig)
    arch='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 470"><style>text{font:18px Arial;fill:#29243e}rect{fill:#eeebfa;stroke:#7660ab;stroke-width:2}path{stroke:#645080;stroke-width:3;fill:none}</style><rect x="280" y="15" width="540" height="60" rx="12"/><text x="550" y="53" text-anchor="middle">Previous/current images → shared YOLOv8n</text><path d="M550 75 V115 M180 115 H920 M180 115 V150 M550 115 V150 M920 115 V150"/><rect x="20" y="150" width="320" height="100" rx="12"/><rect x="390" y="150" width="320" height="100" rx="12"/><rect x="760" y="150" width="320" height="100" rx="12"/><text x="180" y="190" text-anchor="middle">Detection Head</text><text x="180" y="222" text-anchor="middle">boxes/classes | Ldet</text><text x="550" y="190" text-anchor="middle">Own Motion Head</text><text x="550" y="222" text-anchor="middle">KF correction | Lmotion</text><text x="920" y="190" text-anchor="middle">Own Identity Head</text><text x="920" y="222" text-anchor="middle">same/different | Lid</text><text x="550" y="300" text-anchor="middle">Alternating paired-image tasks; all active losses backpropagate into shared layers</text><path d="M180 250 V340 H550 M550 250 V340 M920 250 V340 H550 M550 340 V375"/><rect x="220" y="375" width="660" height="65" rx="12"/><text x="550" y="415" text-anchor="middle">Own Kalman + identity-aware Hungarian → tracked IDs</text></svg>'''
    (c.OUT/'architecture.svg').write_text(arch)
    control,feature,raw,selected=means
    net=selected['IDF1']-control['IDF1'];direct=selected['IDF1']-feature['IDF1']
    summary=dict(means=means,selections=choices,net_IDF1_delta=net,direct_identity_scoring_IDF1_delta=direct,
        net_HOTA_delta=selected['HOTA']-control['HOTA'],direct_HOTA_delta=selected['HOTA']-feature['HOTA'],data=inventory['totals'])
    c.save(c.OUT/'summary.json',summary)
    verdict=('Net identity systemက matched controlထက် mean IDF1နဲ့HOTAနှစ်ခုလုံး တက်ပါတယ်။ သို့သော် selected scoringမှာ IDSWနဲ့Fragတိုးပြီး seedတစ်ခုမှာ IDF1/HOTAပါကျပါတယ်။ ပိုကောင်းတဲ့ modelအဖြစ် အပြီးသတ်မသတ်မှတ်သေးပါ။' if net>0 and selected['HOTA']>control['HOTA'] else 'Net identity systemက matched controlထက် IDF1နဲ့HOTAနှစ်ခုလုံး တိုးတက်ကြောင်း မပြနိုင်သေးပါ။ Modelတည်ဆောက်ခြင်းအောင်မြင်တာနဲ့ trackingတိုးတက်တာကို ခွဲပြရပါမယ်။')
    checks=json.loads((c.OUT/'target_checks.json').read_text());totals=inventory['totals'];stats=[]
    for part,d in totals.items():stats.append(dict(partition=part,image_pairs=d['image_pairs'],same=d['positive'],different=d['labelled_pairs']-d['positive'],labelled_pairs=d['labelled_pairs']))
    text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><title>Shared identity model — actual lost queries</title><style>body{{font-family:Arial,"Myanmar Sangam MN",sans-serif;max-width:1120px;margin:auto;padding:30px;background:#f4f2f8;color:#29243e;line-height:1.95}}section{{background:white;padding:26px;border-radius:18px;margin:22px 0}}h1,h2{{color:#5a438c}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.box{{background:#eeebfa;padding:18px;border-radius:12px}}</style>
<h1>နေရာခန့်မှန်းခြင်းအပြင် လူတူ/လူမတူကိုပါ သင်ပေးခြင်း</h1><p>2026-12-01 • Own shared Detection + Motion + Identity neural model • Actual lost-track candidate queries</p>
<section><h2>၁။ ဘာအသစ်တည်ဆောက်ထားသလဲ?</h2><img src="architecture.svg"><p>Motion modelက ဒီလူဘယ်နေရာရောက်နိုင်သလဲကို သင်ပါတယ်။ Identity modelက ဒီboxဟာ အရင်လူပဲလားကို သင်ပါတယ်။ ဒီတစ်ခါ own identity headကို <b>shared YOLO features</b> ပေါ်မှာထည့်ပြီး backpropagationနဲ့သင်ပါတယ်။ Frozen-feature classifierတစ်ခုတည်း မဟုတ်ပါ။</p><div class="box">{verdict}</div></section>
<section><h2>၂။ Real casesက ဘယ်ကရသလဲ?</h2><p>V5ရဲ့ actual tracking rollout queries149ခုကို archived detections/featuresနဲ့ ပြန်replayလုပ်ပြီး past observation box၊sourceframeနဲ့ current candidate boxesကို ပြန်ဖော်ထားပါတယ်။ GTကို rolloutပြီးမှ offline labelစစ်ဖို့သုံးပါတယ်။ Sourceရဲ့နောက်ဆုံး observationsနှစ်ခုက လူတစ်ယောက်တည်းဖြစ်ရပြီး currentcandidateက unique validGTနဲ့IoU≥.5ရှိမှ labelပေးပါတယ်။ Unknown/ignore/ambiguous pairsကို negativeအဖြစ် အတင်းမသတ်မှတ်ပါ။</p>{table(stats,['partition','image_pairs','labelled_pairs','same','different'])}<p>Train source identities33ခု၊validation source identities9ခုသာရှိပါတယ်။ ဒါဟာ <b>small anchored subset</b> ဖြစ်ပါတယ်။ Real candidate queriesတွေဟာ proven wrong matchesအားလုံးမဟုတ်ပါ—correct positive/negative opportunitiesလည်းပါပါတယ်။ Scene-qualified person identitiesကို train/validationကြားမရောပါ။</p><p>Already-outputဖြစ်နေတဲ့လူအတွက် same-person labelက မှန်နိုင်ပါတယ်။ ဒါပေမယ့် recoveryလုပ်သင့်တယ်ဆိုတဲ့ labelနဲ့မတူပါ။ ဒီ experimentမှာ <b>extra late recovery passမထည့်ဘဲ existing stage poolsထဲမှာသာ scoreပြင်ပါတယ်</b>။ Detectorက duplicate boxesပေးရင် duplicate-person outputsလုံးဝမဖြစ်တော့ဘူးလို့တော့ မဆိုပါ။</p></section>
<section><h2>၃။ Identity MLP equation</h2><p>Past observed detection feature <b>a∈R⁶⁴</b>၊current detection feature <b>b∈R⁶⁴</b> ကို P3 ROI3×3 mean pooling +L2 normalizationနဲ့ယူပါတယ်။</p><p><b>x=[|a−b|,a⊙b]∈R¹²⁸</b><br>LayerNorm128 → Linear64 → ReLU → Linear16 → ReLU → Linear1 → logit z<br>မြင်သာအောင်ပြလိုလျှင် score=σ(z) ဖြစ်ပါတယ်။ A/Bအစဉ်ပြောင်းလည်း inputတူတဲ့ symmetric headဖြစ်ပြီး parameters<b>9,569</b>ရှိပါတယ်။ Motion head16,034နဲ့ detectorshared weightsလည်းပါပါတယ်။</p><p>Identitytrainingမှာ featuresကို imageကနေ gradientsနဲ့ပြန်တွက်ပါတယ်။ လက်ရှိGTboxကို inputROIအဖြစ်မပေးပါ—<b>observed detection boxes</b> ကိုပေးပါတယ်။ GTIDကို neural inputထဲမထည့်ပါ။</p></section>
<section><h2>၄။ ဘယ် lossတွေကို ဘယ်အချိန်သင်သလဲ?</h2><p>Motion image-pair batchမှာ <b>L=Ldet+10Lmotion</b>၊actualidentity image-pair batchမှာ <b>L=Ldet+Lidentity</b> ဖြစ်ပါတယ်။ တစ်batchထဲမှာ targetsအားလုံးအမြဲရှိတာမဟုတ်လို့ task batchesကိုရောစပ် trainပါတယ်။ Identity lossက BCEWithLogits၊trainpos_weight=230/95ပါ။ Pairတစ်ခုချင်းကိုပျမ်းမျှယူထားလို့ exactglobalclassbalanceလို့ မဆိုပါ။</p><p>Identitylossမပါသော <b>data-matched control</b> ကိုလည်း sameextraimages၊samebatchorder၊sameupdatesပေးပါတယ်။ ဒါမှ identity labelသင်ခြင်းအကျိုးနဲ့ detectionimagesပိုရခြင်းအကျိုးကို ခွဲနိုင်ပါတယ်။ Controlက modelအဟောင်းပြန်သုံးတာမဟုတ်ဘဲ <b>တူညီတဲ့new architectureမှာ identitytrainingပိတ်ထားခြင်း</b> ပါ။</p><p>Seedsသုံးခု×armsနှစ်ခု၊fixed2epochs။ တစ်armမှာ678updates—motion480၊extraidentityimage198—ဖြစ်ပြီး စုစုပေါင်း<b>4,068updates</b>ပါ။ Shared detectorlr1e−5၊motion1e−4၊identity1e−3၊AdamW၊clip10၊single-threaddeterministicပါ။ BNstatsနဲ့DFLကိုသာ fixedထားပါတယ်။</p><p>Identity lossတစ်ခုတည်းနဲ့ shared gradientစစ်ရာ Backbone norm <b>{checks['identity_only_shared_gradient_norms']['backbone']:.4f}</b>၊Neck norm <b>{checks['identity_only_shared_gradient_norms']['neck']:.4f}</b> ရပါတယ်။ ဒါက trainingbatchတစ်ခုရဲ့ proofဖြစ်ပြီး gradientweightအကောင်းဆုံးလို့မဆိုပါ။</p><img src="learning.png"></section>
<section><h2>၅။ Trackingမှာ ဘယ်လိုသုံးသလဲ?</h2><p><b>Sij=IoUij+γtanh(zij)</b>။ Confirmed lost tracks၊pastobservations≥2၊elapsed2..8framesဖြစ်သော rowsကိုသာပြင်ပါတယ်။ OriginalIoUgateကိုလည်းမဖြုတ်ပါ။ Adjustedscoreမလုံလောက်ရင် unmatchedဖြစ်နိုင်ပါတယ်။ OwnHungarianနဲ့ dummycolumnsက one-to-one matchingကို ထိန်းပါတယ်။ Newlow-scorebirths၊newlate-recoveryမပါပါ။ Motioncorrectionα=1ကို armsအားလုံးမှာတူညီထားပါတယ်။</p><p>γ=0မှာ identityscoreမသုံးပါ။ Samecheckpoint,detections,motioncentresနဲ့ originalowntracker outputsတူကြောင်း <b>frameတိုင်း</b> စစ်ထားပါတယ်။ γက sigmoidprobabilitythresholdမဟုတ်ပါ။ Sigmoid0.5classificationနဲ့ ဒီsoftmatchingruleကို မရောပါနဲ့။</p></section>
<section><h2>၆။ Validationရွေးချယ်မှု</h2>{table(selections,['seed','selected_gamma','validation_IDF1','validation_HOTA'])}<p>Full636validationframes09/13မှာγ0/.05/.1/.2ထဲက IDF1→HOTA→fewerIDSW→smallergammaနဲ့ရွေးပြီး choicesအားလုံးကိုhashနဲ့ထိန်းပြီးမှ evaluation625frames02/10ကိုစမ်းပါတယ်။ Rawγ.1က ကြိုသတ်မှတ်ထားသောdiagnosticဖြစ်ပြီး testscoreမြင်ပြီးနောက်ရွေးမထားပါ။</p></section>
<section><h2>၇။ Evaluationရလဒ်—seedသုံးခု ပျမ်းမျှ</h2>{table(means,['group','IDF1','HOTA','IDSW','FP','FN','Frag'])}<img src="comparison.png"><p><b>Net effect:</b> selectedidentitysystem−data-matchedcontrol IDF1 <b>{net:+.3f}</b>၊HOTA <b>{selected['HOTA']-control['HOTA']:+.3f}</b>။<br><b>Direct identitymatching:</b> sameidentity-trainedcheckpointမှာ selectedγ−γ0 IDF1 <b>{direct:+.3f}</b>၊HOTA <b>{selected['HOTA']-feature['HOTA']:+.3f}</b>။</p><p>Trainingonlyγ0နဲ့controlကွာတာက identity supervisionကြောင့် sharedfeatures/otherheadsပြောင်းတဲ့အကျိုးပါ။ γ0နဲ့selectedγကွာတာက inferenceidentityscoringထည့်တဲ့အကျိုးပါ။ Netgainတစ်ခုလုံးကို identitymatchingheadတစ်ခုတည်းရဲ့အကျိုးလို့ မပေါင်းပြောရပါ။ ဒီရလဒ်မှာ identitytrainingonlyက IDSW {control['IDSW']:.1f} → {feature['IDSW']:.1f} လျော့စေသော်လည်း selectedscoreထည့်လျှင် {selected['IDSW']:.1f} ဖြစ်လာပါတယ်။ Supervisionအကျိုးနဲ့scoreအသုံးချမှုအန္တရာယ်ကို ခွဲမြင်ရပါတယ်။ Rawγ.1meanက selectedထက်ကောင်းနေပေမယ့် testမြင်ပြီးအဲဒါကိုအကောင်းဆုံးအဖြစ် ပြန်မရွေးထားပါ။</p>{table(rows,['seed','group','IDF1','HOTA','IDSW','FP','FN'])}</section>
<section><h2>၈။ လက်ရှိကန့်သတ်ချက်</h2><p>Trainidentitypairs325ခုနဲ့sourceidentities33ခုက နည်းပါတယ်။ ValidationBCEက epoch1နောက် epoch2မှာ seedသုံးခုလုံးပြန်တက်နေပါတယ်။ ဒါဟာ overfittingနဲ့ကိုက်ညီတဲ့patternဖြစ်နိုင်ပေမယ့် errorsအားလုံးရဲ့တစ်ခုတည်းသောအကြောင်းရင်းလို့မဆိုပါ။ ဒီစမ်းသပ်မှုမှာ fixedfinalepoch2ကို ကြိုသတ်မှတ်ထားပြီး epoch1bestcheckpointကို နောက်မှရွေးမထားပါ။</p><p>Labelsရသောanchoredqueriesသာပါပြီး sourceidentityunknown/conflictများစွာမပါပါ။ Trainqueriesက oldKF/IoUrolloutsကလာပြီး newmodelရဲ့ candidate distributionsနဲ့ ကွာနိုင်ပါတယ်။ Softidentityruleက strongwrongIoUကို အမြဲvetoမလုပ်နိုင်သလို originalIoUgateအပြင်ကtruepersonကိုလည်းမကယ်နိုင်ပါ။ Missingdetectionsကိုဒီheadကဖန်တီးမပေးပါ။</p><p>နောက်ဆက်စမ်းသင့်တာက identitydatacoverageပိုများအောင်လုပ်ခြင်း၊validationအခြေပြုearlystoppingနဲ့ conservative scoreအသုံးချမှုကို သီးခြားစမ်းခြင်းပါ။ ဒီပြင်ဆင်ချက်တွေကို ယခု runမှာ မလုပ်ရသေးပါ။ Allscenesကိုpreviousresearchမှာကြည့်ပြီးသားပါ။ Development-only၊SDကCI/significanceမဟုတ်ပါ။ Safeidentityallocationmetricနဲ့independentmaximum-overlaporacleကို method/sceneတိုင်းစစ်ပြီး complete-sequenceIDF1/HOTAတွက်ပါတယ်။</p></section>
<section><h2>၉။ Professor ကိုပြောရန်</h2><p>이번에는 위치 보정만 학습하는 대신, 실제 lost-track 후보에서 같은 사람과 다른 사람을 구분하는 identity head를 추가했습니다. 검출과 motion, identity가 YOLO의 특징을 공유하고, identity 손실도 backbone과 neck까지 역전파되도록 구현했습니다. 추가 이미지의 효과와 identity supervision의 효과를 분리하려고, 같은 이미지와 같은 업데이트 수를 사용하는 control도 함께 학습했습니다. 기존 매칭 단계와 IoU gate는 유지하고, lost track의 후보 점수만 identity logit으로 보정했습니다. 다만 실제 label이 확실한 학습 pair가325개로 적고, 두번째 epoch에서 검증 손실이 다시 증가했습니다. 따라서 구현 검증과 추적 성능 향상을 구분해서 보고하겠습니다.</p></section>
<p><a href="verification.json">Verification</a> · <a href="target_checks.json">Identity gradient/gate tests</a> · <a href="selected_evaluation.csv">All selected/raw results</a> · <a href="paired_deltas.csv">Separated effects</a> · <a href="data_inventory.json">Actual data</a> · <a href="plan.json">Protocol</a></p></html>'''
    (c.OUT/'report_my.html').write_text(text)
    files=list(c.HERE.glob('*.py'))+list(c.OUT.glob('*.json'))+list(c.OUT.glob('*.csv'))+list(c.OUT.glob('*.png'))+list(c.OUT.glob('*.svg'))+list(c.OUT.glob('*.html'))
    if (c.HERE/'README.md').exists():files.append(c.HERE/'README.md')
    c.save(c.OUT/'delivery_checks.json',dict(hashes={str(p.relative_to(c.HERE)):c.digest(p) for p in files if p.name!='delivery_checks.json'}))
    print(c.OUT/'report_my.html')
if __name__=='__main__':main()

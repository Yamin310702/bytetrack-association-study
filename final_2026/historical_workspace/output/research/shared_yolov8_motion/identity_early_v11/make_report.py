"""Early stopping vs expanded training diversity,with actual seen-data accounting."""
import config_early as c
import json,csv,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/early_v11_mpl')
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
    data=json.loads((c.OUT/'data_inventory.json').read_text());metrics=[typed(r) for r in read(c.OUT/'tracking/evaluation/combined_metrics.csv')]
    rows=[];selection=[]
    for arm in ['fixed2']+c.ARMS:
        for seed in c.SEEDS:
            if arm=='fixed2':rounds=2;run=2;updates=678;bestupdates=678;bce=float(next(r for r in read(c.folder('small_ES',seed)/'epochs.csv') if int(r['round'])==2)['identity_BCE']);images=99;pairs=325;ids=33
            else:
                s=json.loads((c.folder(arm,seed)/'summary.json').read_text());rounds=s['best_round'];run=s['rounds_run'];updates=s['updates'];bestupdates=s['best_updates'];bce=s['best_BCE'];images=s['best_exposure']['unique_image_pairs'];pairs=s['best_exposure']['unique_labelled_pairs'];ids=s['best_exposure']['source_identities']
            selection.append(dict(arm=arm,seed=seed,selected_round=rounds,rounds_run=run,run_updates=updates,checkpoint_updates=bestupdates,validation_BCE=bce,
                selected_images=images,selected_labelled_pairs=pairs,selected_source_people=ids,fixed_gamma=c.GAMMAS[seed],beats_initial_BCE=bce<json.loads((c.folder('small_ES',seed)/'summary.json').read_text())['initial_BCE']))
            for label,g in [('scoring_off',0.),('fixed_scoring',c.GAMMAS[seed])]:
                name=f'{arm}_s{seed}_g{round(g*100):03d}';a=next(r for r in metrics if r['variant']==name);rows.append(dict(arm=arm,seed=seed,mode=label,**a))
    c.write(c.OUT/'selected_checkpoints.csv',selection);c.write(c.OUT/'evaluation_selected.csv',rows)
    means=[]
    for arm in ['fixed2']+c.ARMS:
        for mode in ['scoring_off','fixed_scoring']:
            a=[r for r in rows if r['arm']==arm and r['mode']==mode];m=dict(arm=arm,mode=mode)
            for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
                m[k]=float(np.mean([r[k] for r in a]));m[k+'_SD']=float(np.std([r[k] for r in a],ddof=1))
            means.append(m)
    c.write(c.OUT/'evaluation_means.csv',means)
    primary=[r for r in means if r['mode']=='fixed_scoring'];fixed,small,large=primary
    deltas=[]
    for seed in c.SEEDS:
        by={arm:next(r for r in rows if r['arm']==arm and r['seed']==seed and r['mode']=='fixed_scoring') for arm in ['fixed2']+c.ARMS}
        for label,a,b in [('early_stopping',by['small_ES'],by['fixed2']),('expanded_data',by['expanded_ES'],by['small_ES'])]:
            deltas.append(dict(seed=seed,comparison=label,**{k+'_delta':a[k]-b[k] for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']}))
    c.write(c.OUT/'paired_deltas.csv',deltas)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,key in zip(axes,['IDF1','HOTA','IDSW']):
        v=[r[key] for r in primary];sd=[r[key+'_SD'] for r in primary];top=max(x+d for x,d in zip(v,sd))
        ax.bar(['Original data\nfixed2','Original data\nearly stop','Expanded pool\nearly stop'],v,yerr=sd,capsize=5,color=['#8592a0','#785bb7','#15978c'])
        ax.set_title(key+(' ↓' if key=='IDSW' else ' ↑'));ax.set_ylim(0,top*1.17)
        for i,x in enumerate(v):ax.text(i,x+sd[i]+top*.025,f'{x:.3f}',ha='center',fontsize=9)
    fig.suptitle('Same model/LR/matching rule and fixed per-seed gamma |625-frame development evaluation\nThree-seed mean ± sample SD;no test epoch/threshold selection')
    fig.savefig(c.OUT/'comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True,layout='constrained')
    for ax,arm in zip(axes,c.ARMS):
        for i,seed in enumerate(c.SEEDS):
            h=read(c.folder(arm,seed)/'epochs.csv');s=json.loads((c.folder(arm,seed)/'summary.json').read_text())
            ax.plot([int(r['round']) for r in h],[float(r['identity_BCE']) for r in h],marker='o',label=f'seed{str(seed)[-2:]}')
            selected=next(r for r in h if int(r['round'])==s['best_round']);ax.scatter(s['best_round'],float(selected['identity_BCE']),s=130,facecolors='none',edgecolors='black')
        ax.set_title(arm+' |unweighted validation BCE');ax.set_xlabel('339-update training round');ax.set_xticks([0,1,2,3]);ax.legend(fontsize=8)
    fig.savefig(c.OUT/'early_stopping.png',dpi=160);plt.close(fig)
    pair=read(c.OUT/'validation_pair_audit.csv');pairsummary=[]
    for arm in ['fixed2']+c.ARMS:
        a=[r for r in pair if r['arm']==arm];pairsummary.append(dict(arm=arm,validation_BCE=float(np.mean([float(r['unweighted_BCE']) for r in a])),ROC_AUC=float(np.mean([float(r['ROC_AUC']) for r in a])),F1_at0_5=float(np.mean([float(r['F1_at0_5']) for r in a]))))
    c.write(c.OUT/'validation_pair_summary.csv',pairsummary)
    summary=dict(means=means,selected=selection,data=data['totals'],early_stopping_IDF1_delta=small['IDF1']-fixed['IDF1'],expanded_data_IDF1_delta=large['IDF1']-small['IDF1'],
        early_stopping_HOTA_delta=small['HOTA']-fixed['HOTA'],expanded_data_HOTA_delta=large['HOTA']-small['HOTA'],validation_pair_summary=pairsummary)
    c.save(c.OUT/'summary.json',summary)
    stats=[dict(pool=k,**v) for k,v in data['totals'].items()]
    exposure=read(c.OUT/'exposure_audit.csv');selectedexposure=[r for r in exposure if r['checkpoint']=='selected']
    esverdict=('Early stoppingကဒီrunမှာ mean IDF1/HOTAနှစ်ခုလုံးကို fixed2ထက်ကောင်းစေပါတယ်။' if small['IDF1']>fixed['IDF1'] and small['HOTA']>fixed['HOTA'] else 'Early stoppingကvalidationBCEကိုထိန်းနိုင်ပေမယ့် evaluationIDF1/HOTAနှစ်ခုလုံး fixed2ထက်တက်ကြောင်း မပြနိုင်သေးပါ။')
    dataverdict=('Expandeddiversityက smallESထက် meanIDF1/HOTAနှစ်ခုလုံးတက်ပါတယ်။' if large['IDF1']>small['IDF1'] and large['HOTA']>small['HOTA'] else 'Expandeddiversityက smallESထက် evaluationIDF1/HOTAနှစ်ခုလုံးတက်ကြောင်း မပြနိုင်သေးပါ။')
    text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><title>Identity data + early stopping</title><style>body{{font-family:Arial,"Myanmar Sangam MN",sans-serif;max-width:1140px;margin:auto;padding:30px;background:#f4f2f8;color:#2b253e;line-height:1.95}}section{{background:white;padding:26px;border-radius:17px;margin:22px 0}}h1,h2{{color:#58418b}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.box{{background:#eeebfa;padding:18px;border-radius:12px}}</style>
<h1>Identity data တိုးခြင်းနဲ့ Early Stopping ကို ခွဲစမ်းခြင်း</h1><p>2026-12-01 • Same own shared Detection/Motion/Identity model • matchingruleနဲ့learningratesမပြောင်းပါ</p>
<section><h2>၁။ သဘောတူထားတဲ့အစဉ်အတိုင်း</h2><p><b>A:</b> အရင်325identitypairsနဲ့ earlystopping။<br><b>B:</b> identitydataပိုစုံထားတာနဲ့ တူညီတဲ့earlystopping။<br>အရင်fixed2epochmodelကို referenceအဖြစ်ပြန်သုံးပြီး Aနဲ့နှိုင်းရင် stoppingအကျိုး၊ Bနဲ့Aနှိုင်းရင် datadiversityအကျိုးကို ခွဲကြည့်ပါတယ်။</p><div class="box">{esverdict}<br>{dataverdict} သုံးseedရဲ့ tradeoffsနဲ့weakidentityclassificationကိုပါ အောက်မှာဖော်ပြထားပါတယ်။</div></section>
<section><h2>၂။ Data ဘယ်လောက်တိုးထားသလဲ?</h2>{table(stats,['pool','image_pairs','pairs','positive','source_identities'])}<p>မူလ325pairsအားလုံးကိုထိန်းထားပြီး train04/05/11firsthalfကနေ newobserved-imagepairs198ခုထပ်ထည့်ပါတယ်။ Sourcepeopleအသစ်တွေကိုဦးစားပေးပြီး nearbydifferentpeopleထဲက frozenwarmfeaturesအရ hardnegativeတွေကိုရွေးပါတယ်။ Newpoolမှာlow-visibilityendpointpairs153ခု၊annotatedvisibilitydips11ခုပါပါတယ်။ Gap1/2/4/8/16/32က actualobservedtimestampsပါ။ ဒါတွေဟာ actualIDswitchesအားလုံးမဟုတ်သလို physicalocclusionအကြောင်းရင်းကို အတည်ပြုထားတာမဟုတ်ပါ။</p><p>Validationက <b>အဟောင်း26imagepairs/36labels/sourcepeople9ယောက်</b> အတိုင်း filehashအတိအကျမပြောင်းပါ။ Evaluation02/10ကို trainingထဲမထည့်ပါ။ GTကို offline label/miningအတွက်သာသုံးပြီး neuralinferenceinputထဲမထည့်ပါ။</p></section>
<section><h2>၃။ ပိုများတဲ့updatesကြောင့်လားဆိုတာ ဘယ်လိုထိန်းသလဲ?</h2><p>နှစ်armလုံးမှာ <b>roundတစ်ခု=motion240updates+identity-image99updates=339updates</b> တူပါတယ်။ Smallက99recordsကိုတစ်ခါစီသုံးပြီး expandedက297poolထဲက99ကို shuffledrotationနဲ့ယူပါတယ်။ ဒါကြောင့် roundဆိုတာ expandedpoolတစ်ခုလုံးဖြတ်သွားတဲ့epochမဟုတ်ပါ။ Moredataavailabilityနဲ့ actuallyseenexamplesကို မရောရပါ။</p>{table(selectedexposure,['arm','seed','unique_image_pairs','unique_labelled_pairs','source_identities','additional_images','low_visibility_images','visibility_dip_images'])}<p>Expandedrunရဲ့ trainingအဆုံးမှာ888labels/141peopleအားလုံးကိုမြင်ထားပေမယ့် ရွေးထားသော round1checkpointက labels287–321၊sourcepeople68–78ကိုသာမြင်ထားပါတယ်။ ဒီcomparisonက <b>တူညီတဲ့updatebudgetအတွင်း diversityပိုစုံခြင်း</b> ကိုစမ်းတာဖြစ်ပြီး888labelsအားလုံးကိုselectedcheckpointမှာသင်ပြီးပြီလို့မဆိုပါ။ NewimagepairsမှာLdetလည်းပါလို့ gainရှိရင် identitylabelsတစ်မျိုးတည်းကြောင့်လို့မဆိုနိုင်ပါ။</p></section>
<section><h2>၄။ Early stopping rule</h2><p>အများဆုံး6rounds၊patience2၊min_delta1e−4။ <b>မပြောင်းထားတဲ့validationpairsရဲ့ unweightedBCEအနည်းဆုံး trainedround1..6</b> ကိုသိမ်းပါတယ်။ Epoch0ကreferenceသာဖြစ်ပြီးရွေးချယ်မယ့်trainedmodelထဲမပါပါ။ WeightedtrainingBCEနဲ့unweightedvalidationBCEကို မရောပါ။ Trainingpos_weight=230/95ကို armsနှစ်ခုလုံးမှာ မပြောင်းပါ။</p><p>Trackingvalidationရလဒ်က diagnosticသာဖြစ်ပြီး checkpointကိုပြန်မရွေးပါ။ Gammaကိုလည်း အရင်တန်ဖိုး <b>.2/.2/.05</b> အတိုင်းseedတစ်ခုချင်းမှာထားပါတယ်။</p>{table(selection,['arm','seed','selected_round','rounds_run','run_updates','checkpoint_updates','validation_BCE','beats_initial_BCE'])}<img src="early_stopping.png"><p>အားလုံးround3မှာရပ်ပြီး round1ကိုရွေးပါတယ်။ Earlystoppingက fixed2ထက် trainingupdatesပိုသက်သာတယ်လို့မဆိုပါ—runက3roundsလုပ်ပြီး deployedweightsက1roundဖြစ်တာပါ။ Smallarmရဲ့first2roundsweightsကoldfixed2modelနဲ့bit-for-bitတူကြောင်းစစ်ထားပါတယ်။ Trainedbestတချို့က initializationBCEကိုမကျော်သေးကြောင်း beats_initial_BCE columnမှာဖော်ပြထားပါတယ်။</p></section>
<section><h2>၅။ Modelနဲ့matchingကို မပြောင်းပါ</h2><p>SharedtrainableYOLOv8n+MotionHead16,034params+IdentityHead9,569paramsအတိုင်းပါ။ Motionbatches:Ldet+10Lmotion၊identitybatches:Ldet+weightedBCE။ AdamWdetector1e−5/motion1e−4/identity1e−3၊clip10၊BNstats/DFLfixed၊single-threaddeterministicပါ။</p><p>Matching <b>score=IoU+γtanh(identitylogit)</b>၊originalIoUgate၊stagepools/lifecycle၊lostscope2..8frames၊motionα1အားလုံးတူပါတယ်။ Originalinferencefunctionရဲ့codeobjectကို isolatednewglobalsနဲ့ပြန်သုံးပြီးoldcode/outputsမပြောင်းပါ။ γ0branchကoldowntrackerနဲ့frameတိုင်းတူကြောင်းဆက်စစ်ပါတယ်။</p></section>
<section><h2>၆။ Evaluationရလဒ်—seedသုံးခု ပျမ်းမျှ</h2>{table(primary,['arm','IDF1','HOTA','IDSW','FP','FN','Frag'])}<img src="comparison.png"><p><b>Earlystopping effect:</b> smallES−fixed2 IDF1 {small['IDF1']-fixed['IDF1']:+.3f}၊HOTA {small['HOTA']-fixed['HOTA']:+.3f}။<br><b>Expandeddata effect:</b> expandedES−smallES IDF1 {large['IDF1']-small['IDF1']:+.3f}၊HOTA {large['HOTA']-small['HOTA']:+.3f}။</p><p>မူလfixed2နဲ့နှိုင်းရင် expandedESက IDSW {fixed['IDSW']:.1f} → {large['IDSW']:.1f} နဲ့FP {fixed['FP']:.1f} → {large['FP']:.1f} လျော့ပေမယ့် FN {fixed['FN']:.1f} → {large['FN']:.1f} တိုးပါတယ်။ အားလုံးကောင်းလာပြီလို့ မဆိုပါ။ Modelတူညီတဲ့γ0diagnosticနဲ့fixedγရလဒ်တွေကိုလည်း ခွဲပြထားပါတယ်။ Expandedmodelမှာγ0→fixedγကIDF1ကိုတိုးစေပေမယ့်IDSWလည်းပြန်တိုးနေပါတယ်။ Matchingruleကိုသီးခြားပြင်စမ်းဖို့လိုနိုင်ပေမယ့်ဒီrunမှာမပြောင်းထားပါ။ Seedကိုtestscoreအကောင်းဆုံးနဲ့ရွေးမထားပါ။</p>{table(means,['arm','mode','IDF1','HOTA','IDSW','FP','FN','Frag'])}</section>
<section><h2>၇။ BCEနည်းလာတာနဲ့ လူခွဲတတ်ပြီလား?</h2>{table(pairsummary,['arm','validation_BCE','ROC_AUC','F1_at0_5'])}<p>Validationpair36ခုတည်းအပေါ်မှာ ROC/AUCနဲ့threshold.5diagnosticကိုထပ်စစ်ပါတယ်။ BCEနည်းလာတာက confidenceပိုသင့်လျော်လာခြင်းကြောင့်လည်းဖြစ်နိုင်ပြီး လူတူ/မတူခွဲခြားမှုကောင်းလာပြီလို့တစ်ခုတည်းမဆိုနိုင်ပါ။ Expandedseedတချို့ကthreshold.5မှာ pairsအားလုံးကိုsameလို့ပြောနေပါတယ်။ အပြည့်အစုံTP/FP/FNနဲ့same/differentmean scoresကို <a href="validation_pair_audit.csv">pairaudit</a> မှာကြည့်နိုင်ပါတယ်။ အဲဒီdiagnosticsနဲ့checkpointပြန်မရွေးထားပါ။</p></section>
<section><h2>၈။ အကန့်အသတ်နဲ့ နောက်စမ်းသင့်တာ</h2><p>Validationsourcepeople9ယောက်သာရှိပြီး correlatedpairsပါ။ Sceneအားလုံးကိုpreviousresearchမှာစစ်ထားပြီးသားဖြစ်လို့ pristineindependenttestမဟုတ်ပါ။ Three-seedSDကCI/significanceမဟုတ်ပါ။ Dataပိုစုံခြင်း၊checkpointရွေးခြင်းနဲ့currentmatchingruleတို့ကိုဒီrunကခွဲပြပေမယ့် bestpossibleidentitymodelအဖြစ်မသတ်မှတ်ပါ။</p><p>Matchingruleကိုပြင်စမ်းတာကို ဒီrunမှာမလုပ်ထားပါ။ လက်ရှိရလဒ်က မလုံလောက်သေးရင် validationsetပိုစုံခြင်း၊identityseparationကိုတိုင်းသောcriteriaနဲ့conservativematchingကို နောက်experimentအဖြစ် သီးခြားစမ်းရပါမယ်။ Currentruleနဲ့γကိုအားလုံးမှာအတူတူထိန်းထားတာကြောင့် modellogitscaleပြောင်းလာမှုရဲ့အကျိုးလည်းပါဝင်ပါတယ်။</p><p>SafeallocationTrackEvalနဲ့ method/sceneတိုင်းIDTP/IDFP/IDFNကိုindependentmaximum-overlaporacleနဲ့စစ်ပြီးfull-sequenceIDF1/HOTAတွက်ပါတယ်။ Chunkပျမ်းမျှမယူပါ။</p></section>
<section><h2>၉။ Professor ကို ရှင်းပြရန်</h2><p>이번에는 기존 identity 데이터에 early stopping을 적용하는 실험과, 더 다양한 identity 데이터를 추가한 실험을 분리했습니다. 모델, 학습률, loss weight, 매칭 규칙과 기존 gamma는 그대로 유지했습니다. 학습 pool은325pair,33명에서888pair,141명으로 늘렸고 검증 데이터는 그대로 두었습니다. 다만 업데이트 횟수의 영향을 줄이기 위해 한 round를339번의 업데이트로 고정했습니다. 그래서 선택된 checkpoint가 전체888pair를 모두 본 것은 아니며, 실제로 본 identity 수를 따로 기록했습니다. 두 조건 모두 검증 BCE로round1을선택하고 round3에서종료했습니다. 검증 loss가줄어든것과실제ID유지가좋아진것은다르므로평가의IDF1,HOTA,IDswitch를함께보고하겠습니다.</p></section>
<p><a href="selected_checkpoints.csv">Checkpoint/updates</a> · <a href="evaluation_selected.csv">All evaluation</a> · <a href="paired_deltas.csv">Paired effects</a> · <a href="exposure_audit.csv">Actually seen data</a> · <a href="verification.json">Verification</a> · <a href="plan.json">Protocol</a></p></html>'''
    (c.OUT/'report_my.html').write_text(text)
    files=list(c.HERE.glob('*.py'))+list(c.OUT.glob('*.json'))+list(c.OUT.glob('*.csv'))+list(c.OUT.glob('*.png'))+list(c.OUT.glob('*.html'))
    if (c.HERE/'README.md').exists():files.append(c.HERE/'README.md')
    c.save(c.OUT/'delivery_checks.json',dict(hashes={str(p.relative_to(c.HERE)):c.digest(p) for p in files if p.name!='delivery_checks.json'}))
    print(c.OUT/'report_my.html')
if __name__=='__main__':main()

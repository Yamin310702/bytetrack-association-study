"""Independently verify diagnostic accounting and produce a compact bilingual report."""
import csv,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))
def n(r,k):return int(r.get(k) or 0)
def selected(rows,**kwargs):return next(r for r in rows if all(r[k]==str(v) for k,v in kwargs.items()))
cov=read('coverage.csv');fn=read('FN_decomposition.csv');rec=read('recovery_common_anchors.csv');ev=read('recovery_events.csv');ci=read('bootstrap_CI.csv');met=read('metrics_verified.csv');checks=json.loads((OUT/'checks.json').read_text())
assert checks['frames']==2652 and checks['valid_GT']==53890 and all(checks['custom_replay_exact'].values())
methods=['joint_plain','priority_fused_lap','official_reference'];labels=['Previous custom','Current custom','Official ByteTrack']
current=selected(fn,sequence='COMBINED_SEQ',variant='priority_fused_lap',visibility_band='ALL')
for r in fn:
    assert n(r,'FN')==sum(n(r,k) for k in ['no_cached_box_at_001_IoU050','support_only_score_below_010','support_ge_010_but_CLEAR_FN'])
    assert n(r,'support_ge_010_but_CLEAR_FN')==sum(n(r,k) for k in r if k.startswith('reason__'))
for r in rec:
    assert n(r,'common_anchor_events')==sum(n(r,k) for k in ['same_ID','different_ID','no_post_match'])
    assert n(r,'detection_conditioned_events')==sum(n(r,'detection_conditioned_'+k) for k in ['same_ID','different_ID','no_post_match'])
    assert n(r,'full_5frame_events')==sum(n(r,'full_5frame_'+k) for k in ['same_ID','different_ID','no_post_match'])
for kind in ['visibility_lt_030','detector_support_dropout']:
    for band in ['ALL','01_02','03_05','06_15','16_30','31_plus']:
        rr=[r for r in rec if r['kind']==kind and r['gap_band']==band]
        assert len({r['common_anchor_events'] for r in rr})<=1
# Recompute observed combined metrics independently from per-sequence counts.
for m in methods:
    rows=[r for r in met if r['variant']==m and r['sequence']!='COMBINED_SEQ'];total=selected(met,variant=m,sequence='COMBINED_SEQ')
    for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert sum(n(r,k) for r in rows)==n(total,k)
    idf=200*n(total,'IDTP')/(2*n(total,'IDTP')+n(total,'IDFP')+n(total,'IDFN'))
    assert abs(idf-float(total['IDF1']))<1e-10
with np.load(OUT/'bootstrap_draw_metrics.npz') as saved:
    for m in methods:assert saved[m].shape==(5000,6) and np.isfinite(saved[m]).all()
    for row in ci:
        j=['FP','FN','IDSW','Frag','IDF1','HOTA'].index(row['metric'])
        delta=np.subtract(saved[row['variant']][:,j],saved[row['reference']][:,j]);lo,hi=np.percentile(delta,[2.5,97.5])
        assert abs(lo-float(row['bootstrap_low_025']))<1e-10 and abs(hi-float(row['bootstrap_high_975']))<1e-10
report=['COVERAGE, TRACKER RETENTION, OCCLUSION RECOVERY AND UNCERTAINTY','',
 'Scope: seven previously inspected MOT17 half-validation windows; 2652 frames; 53890 valid pedestrian GT observations (person-frame instances, not unique people). No detector inference/training or tracker change.',
 'Previous custom = joint_plain; current custom = priority_fused_lap; official = pinned ByteTrack reproduced exactly in earlier replay. Same cached MOT-trained YOLOX detections.',
 '', '1. DETECTION COVERAGE',
 'Supporting detection: raw cached post-NMS person box, score >= stated floor, IoU >= .50 with valid GT. Any-box support can reuse one box for several GT; one-to-one capacity cannot.',
 'floor | GT | any-box supported | any-box % | one-to-one capacity | capacity %']
for floor in [.01,.05,.1,.6,.7]:
    r=selected(cov,sequence='COMBINED_SEQ',visibility_band='ALL',score_floor=floor)
    report.append(f'{floor:.2f} | {r["GT"]} | {r["any_box_supported"]} | {float(r["any_box_coverage_pct"]):.2f} | {r["one_to_one_capacity"]} | {float(r["one_to_one_capacity_pct"]):.2f}')
report+=['At floor .10, any-box coverage is 79.96% for visibility<.30, 95.04% for .30<=visibility<.70, and 98.17% for visibility>=.70.',
 'Raw-cache capacity is optimistic geometry support, not detector AP, precision, calibrated recall or a promise of recoverable tracks. Visibility-band capacities are solved separately and must not be added across bands. Cache starts at .01: absent support may reflect lower score, class/NMS filtering, localization or a truly missing detection.',
 '', '2. ACTUAL CLEAR FN ACCOUNTING',
 'method | total FN | no cache support >=.01 | support only below .10 | support >=.10 but CLEAR FN']
for m,label in zip(methods,labels):
    r=selected(fn,sequence='COMBINED_SEQ',variant=m,visibility_band='ALL')
    report.append(label+' | '+' | '.join(str(n(r,k)) for k in ['FN','no_cached_box_at_001_IoU050','support_only_score_below_010','support_ge_010_but_CLEAR_FN']))
report+=['',f'Current custom: 4414/9180 ({100*4414/9180:.2f}%) FN have no supporting detection at the current .10 floor; 4766/9180 ({100*4766/9180:.2f}%) have geometric support but no CLEAR TP.',
 'The latter 4766 are NOT all recoverable tracker errors: shared boxes, assignment competition, ignored outputs and online constraints coexist. Custom exports raw boxes; official smoothed boxes can sometimes match GT even when the associated raw detector geometry fails .50. Thus raw coverage is not a strict ceiling for official output geometry.',
 '', 'Current custom supported FN trace (hierarchical labels, not unique physical causes):']
reason_labels={
 'support_exported_but_CLEAR_unmatched':'Supporting box exported, but CLEAR assigns no TP for this GT',
 'unused_low_active_pool_no_IoU_edge':'Unused low box; active confirmed pool exists but no eligible predicted-IoU edge',
 'unused_low_no_active_confirmed_track':'Unused low box; no active confirmed track available',
 'unused_low_previous_GT_track_lost_ineligible':'Unused low box overlaps previous GT-associated retained lost track; low stage excludes it',
 'unused_high_below_birth_070':'Unmatched high box .60-.70 cannot start a new track',
 'unused_high_newborn_confirmation_wait':'Unmatched high box starts a tentative track, awaits confirmation',
 'unused_low_active_edge_assignment_competition':'Unused low box has an eligible active edge but loses assignment',
 'unused_low_tentative_track_ineligible':'Unused low box overlaps a tentative track excluded from low matching',
 'support_exported_but_preprocessing_removed':'Supporting output removed during benchmark preprocessing'}
for key,label in reason_labels.items():report.append(f'{n(current,"reason__"+key)} | {label}')
report+=['Official detailed stage labels are intentionally unresolved; no confirmation/lifecycle blame is inferred from smoothed exports alone.',
 '', '3. OCCLUSION / LOW-VISIBILITY ID RECOVERY',
 'Proxy: contiguous valid GT visibility<.30 run, bounded on both sides by visibility>=.30. This is not necessarily complete invisibility or a tracker-lost interval. Missing GT annotation gaps are excluded.',
 '282 bounded low-visibility events. Primary comparison uses the SAME 230 events with an immediately pre-gap CLEAR match in all three methods.',
 'Post-gap: take the FIRST CLEAR match within up to five consecutive valid/visible frames. If first match has a new ID, count different-ID even if the old ID returns later.',
 '49/230 events have fewer than five available visible post frames. Main rates use available windows; a separate full-five-frame sensitivity is reported.',
 'gap frames | common events | previous same ID | current same ID | official same ID']
for band in ['01_02','03_05','06_15','16_30','31_plus','ALL']:
    rr=[selected(rec,variant=m,kind='visibility_lt_030',gap_band=band) for m in methods]
    report.append(band+' | '+rr[0]['common_anchor_events']+' | '+' | '.join(f'{n(r,"same_ID")}/{n(r,"common_anchor_events")} ({float(r["same_ID_rate_pct"]):.2f}%)' for r in rr))
report+=['', 'Detection-conditioned subset: require raw score>=.10/IoU>=.50 support on first post-gap frame. Same 218 events across methods.']
for m,label in zip(methods,labels):
    r=selected(rec,variant=m,kind='visibility_lt_030',gap_band='ALL')
    report.append(f'{label}: {n(r,"detection_conditioned_same_ID")}/218 ({float(r["detection_conditioned_same_ID_rate_pct"]):.2f}%). Full-five-frame sensitivity: {n(r,"full_5frame_same_ID")}/{n(r,"full_5frame_events")} ({100*n(r,"full_5frame_same_ID")/n(r,"full_5frame_events"):.2f}%).')
report+=['', 'Separate detector-dropout recovery: GT remains continuously annotated; supporting raw detection is absent at .10/IoU .50, with support present immediately before and after. This is a detection-support dropout, not confirmed physical occlusion.']
for m,label in zip(methods,labels):
    r=selected(rec,variant=m,kind='detector_support_dropout',gap_band='ALL')
    report.append(f'{label}: same ID {n(r,"same_ID")}/{n(r,"common_anchor_events")} ({float(r["same_ID_rate_pct"]):.2f}%).')
report+=['IDSW_events.csv and IDSW_by_visibility_gap.csv also give all actual CLEAR IDSW by current visibility and missed-match gap, including zero-gap switches; their counts exactly reproduce benchmark IDSW. Gap length is frames, with event-level seconds also provided because source FPS differs.',
 '', '4. PAIRED BOOTSTRAP',
 '5000 paired whole-scene resamples; seven scenes drawn with replacement, same draws for all methods. No frame-chunk bootstrap performed. Complete within-scene trajectories and sequence-local IDs are preserved. No artificial concatenation/reset boundaries.',
 'IDF1 = 200*sum(IDTP)/(2*sum(IDTP)+sum(IDFP)+sum(IDFN)). HOTA recombines per-alpha TP/FP/FN and TP-weighted AssA, then averages sqrt(DetA*AssA) across alpha, as official combine_sequences does. No averaging of scene IDF1 or HOTA.',
 'current minus previous | observed delta | exploratory 95% percentile CI']
for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:
    r=selected(ci,variant='priority_fused_lap',reference='joint_plain',metric=k)
    report.append(f'{k} | {float(r["observed_delta"]):+.4f} | [{float(r["bootstrap_low_025"]):+.4f}, {float(r["bootstrap_high_975"]):+.4f}]')
report+=['Current minus official: IDF1 CI [-1.6480,+2.0523] points; HOTA CI [-.5405,+1.8896] points. These intervals include zero. Current has 27 more IDSW with interval [+7,+50].',
 'Interpretation: current-vs-previous identity gains persist in this exploratory scene resampling, but FN gain does not. Only seven selected, previously inspected clusters; no selection-bias correction, multiple-comparison correction, independent validation or equivalence proof. Intervals do not justify a claim of superiority over official.',
 '', 'မြန်မာလို လွယ်လွယ်ရှင်းပြချက်',
 'စမ်းသပ်မှုက လူ ၅၃,၈၉၀ ယောက်ကို ဆိုလိုတာမဟုတ်ပါ။ Frame တစ်ခုစီမှာရှိတဲ့ GT လူ box များကို ပေါင်းတွက်ထားတဲ့ ၅၃,၈၉၀ observations ဖြစ်ပါတယ်။',
 '၁။ Detection — လက်ရှိ score 0.10 မှာ GT observations 91.81% အတွက် IoU 0.50 ပြည့်တဲ့ box တစ်ခုတော့ ရှိပါတယ်။ ဒါပေမယ့် box တစ်ခုကို လူနှစ်ယောက်အတွက် နှစ်ခါမသုံးဘဲ စစ်ရင် capacity က 88.95% ပါ။ ကွယ်နေတဲ့လူအုပ်စုမှာ any-box coverage 79.96% သာရှိပြီး မြင်သာတဲ့လူအုပ်စုမှာ 98.17% ရှိပါတယ်။',
 '၂။ FN — လက်ရှိ tracker မတွေ့တဲ့ ၉,၁၈၀ observations ထဲက ၄,၄၁၄ ခုမှာ လက်ရှိ threshold နဲ့သုံးနိုင်တဲ့ overlapping box မရှိပါ။ ၄,၇၆၆ ခုမှာ box ရှိပေမယ့် output နဲ့ GT မချိတ်မိပါ။ ဒီ ၄,၇၆၆ ခုလုံးကို tracker ပြင်ရုံနဲ့ ပြန်ကယ်နိုင်မယ်လို့ မဆိုလိုပါ။',
 'ဥပမာ supporting box ထုတ်ပြီးသားဖြစ်ပေမယ့် GT တခြားလူနဲ့ ချိတ်သွားနိုင်ပါတယ်။ Low-score box ရှိပေမယ့် track prediction နဲ့ IoU မပြည့်နိုင်ပါတယ်။ Track က lost ဖြစ်နေလို့ low-stage မှာ ခွင့်မပြုတာ၊ track အသစ် confirmation စောင့်နေတာလည်း ပါပါတယ်။',
 '၃။ Occlusion — အရင် ID ရှိတဲ့ event တူတူ ၂၃၀ ခုကို စစ်ရင် ယခင် custom က ၁၆၆ ခု၊ လက်ရှိ custom က ၁၆၉ ခု၊ official က ၁၇၇ ခုမှာ ID အဟောင်း ပြန်ရပါတယ်။ လက်ရှိပြောင်းလဲမှုက အနည်းငယ်တိုးတက်ပေမယ့် official လောက် မရသေးပါ။',
 'ကွယ်နေချိန် ၁–၂ frame မှာ နည်းလမ်းသုံးခုလုံး 100% ရပါတယ်။ ၃၁ frame နှင့်အထက်မှာ ယခင် custom 46.55%၊ လက်ရှိ custom 50.00%၊ official 53.45% ပါ။ ဒါက gap ရှည်တဲ့ event တွေမှာ ID ဆက်ထိန်းဖို့ ပိုခက်ကြောင်း ဖော်ပြပါတယ်။ Occlusion အရှည်က တစ်ခုတည်းသောအကြောင်းရင်းလို့ မသက်သေပြပါ။',
 '၄။ Bootstrap — scene တစ်ခုလုံးကို အတွဲလိုက် ၅,၀၀၀ ကြိမ် ပြန်ရွေးတွက်ပါတယ်။ IDF1/HOTA ကို chunk score ပျမ်းမျှမယူပါ။ လက်ရှိနှင့်ယခင် FN ကွာခြားချက်အတွက် interval က -100 မှ +105 ဖြစ်လို့ FN ပိုကောင်းလာတယ်လို့ မပြောသင့်ပါ။ Identity metrics တိုးတက်မှုတော့ ဒီ scene resampling အတွင်းမှာ တွေ့ရပါတယ်။',
 'Professor ကိုပြောရန် — “Detection coverage နဲ့ tracker retention နှစ်ခုလုံးမှာ ကန့်သတ်ချက်တွေ တွေ့ပါတယ်။ Matching ပြောင်းလဲမှုက identity metrics ကို တိုးတက်စေပေမယ့် FN မလျော့သေးပါ။ Long low-visibility events မှာ ID ပြန်ရမှု အားနည်းနေဆဲဖြစ်လို့ lost-track recovery ကို နောက်တစ်ဆင့် ထိန်းချုပ်စမ်းသပ်ပါမယ်။ လက်ရှိတွေ့ရှိချက်တွေက development data ပေါ်က ရလဒ်များသာ ဖြစ်ပါတယ်။”',
 '', 'NEXT CONTROLLED EXPERIMENT (not run here)',
 'Keep detector, initialization and current high matching fixed. Add one low-stage lost-track eligibility change with an unchanged control; gate by uncertainty and compare FN/FP/IDSW plus same-ID recovery on identical common-anchor events. Do not simultaneously relax birth/confirmation. Larger recovery is not automatically better.',
 '', 'Reproduce from workspace:',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/coverage_recovery_audit/run.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/coverage_recovery_audit/analyse.py']
(OUT/'report.txt').write_text('\n'.join(report)+'\n')
checks.update(FN_partition_and_reasons_verified=True,common_recovery_denominators_verified=True,bootstrap_quantiles_verified=True,combined_IDF1_formula_verified=True)
(OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2))
# Compact static research figure. English labels avoid platform-dependent Burmese shaping.
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(13,8.4),layout='constrained');blue='#2463A0';teal='#138578';orange='#D48C32';red='#BB526A'
ax=axs[0,0];floors=[.01,.05,.1,.6,.7];rr=[selected(cov,sequence='COMBINED_SEQ',visibility_band='ALL',score_floor=f) for f in floors];pos=np.arange(5)
ax.bar(pos-.18,[float(r['any_box_coverage_pct']) for r in rr],.36,label='Any overlapping box',color=blue);ax.bar(pos+.18,[float(r['one_to_one_capacity_pct']) for r in rr],.36,label='One-to-one capacity',color=teal)
ax.set(xticks=pos,xticklabels=[str(f) for f in floors],ylim=(0,105),ylabel='GT observations (%)',xlabel='Detection score floor',title='A  Raw detection coverage (IoU ≥ 0.50)');ax.legend(fontsize=9,loc='lower left')
ax=axs[0,1];parts=[2759,1655,4766];colors=[red,orange,blue];left=0
for val,color,label in zip(parts,colors,['No cached box ≥ .01','Support only below .10','Support ≥ .10, but FN']):
 ax.barh([0],val,left=left,color=color,label=label);ax.text(left+val/2,0,str(val),ha='center',va='center',color='white',weight='bold');left+=val
ax.set(yticks=[],xlabel='Unmatched GT observations',title='B  Current custom: 9,180 CLEAR false negatives');ax.legend(loc='lower left',bbox_to_anchor=(0,-.38),fontsize=9,frameon=False);ax.set_ylim(-.6,.6)
ax=axs[1,0];bands=['01_02','03_05','06_15','16_30','31_plus'];den=[]
for m,label,color in zip(methods,labels,[blue,teal,orange]):
 rr=[selected(rec,variant=m,kind='visibility_lt_030',gap_band=b) for b in bands];ax.plot(range(5),[float(r['same_ID_rate_pct']) for r in rr],'o-',label=label,color=color)
 if not den:den=[n(r,'common_anchor_events') for r in rr]
ax.set(xticks=range(5),xticklabels=[f'{b}\n(n={v})' for b,v in zip(['1–2','3–5','6–15','16–30','31+'],den)],ylim=(0,105),ylabel='Same-ID return (%)',xlabel='Low-visibility run duration (frames)',title='C  Identical common-anchor events');ax.legend(fontsize=9)
ax=axs[1,1]
for j,k in enumerate(['IDF1','HOTA']):
 r=selected(ci,variant='priority_fused_lap',reference='joint_plain',metric=k);v=float(r['observed_delta']);lo=float(r['bootstrap_low_025']);hi=float(r['bootstrap_high_975']);ax.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='o',capsize=5,color=teal)
ax.axvline(0,color='#777',ls='--');ax.set(yticks=[0,1],yticklabels=['IDF1','HOTA'],ylim=(-.7,1.7),xlabel='Current minus previous (percentage points)',title='D  Exploratory paired scene bootstrap, 95% CI')
fig.suptitle('Detection coverage and identity recovery audit',fontsize=18,weight='bold')
fig.savefig(OUT/'audit_summary.png',dpi=180)
print('PASS: FN accounting, shared event denominators, bootstrap quantiles and aggregate metrics verified.')
print('Report:',OUT/'report.txt')

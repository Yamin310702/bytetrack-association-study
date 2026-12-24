"""Reuse audited full-sequence metric/re-link/bootstrap logic; new explicit method comparisons."""
import csv,importlib.util,inspect,json,os,sys
from pathlib import Path
import numpy as np
import runtime030 as e
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';c=e.c
spec=importlib.util.spec_from_file_location('original_neural_analysis030',ROOT/'neural_recovery_study/analyse.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
METHODS=['none','iou030_cardinal','iou030_lap','iou030_tuned','frozen_mlp030','mlp030','mlp050_replay']
LABELS=['No recovery','IoU .30','IoU .30 LAP','IoU .30 tuned','Frozen MLP → .30','Retrained MLP .30','Previous MLP .50']
COLORS=['#2463A0','#A8B4BF','#C3CBD4','#138578','#AA9AC7','#D3923D','#8268AD']
def read(name):return list(csv.DictReader((OUT/name).open()))
def select(rows,**kwargs):return next(q for q in rows if all(q[k]==v for k,v in kwargs.items()))

def report030(recovery,ci,stagecounts):
    combined=read('combined_metrics.csv');training=read('training_summary.csv');data=json.loads((OUT/'data_checks.json').read_text())
    lines=['EXPANDED IoU .30 CANDIDATE GRAPH + RETRAINED MLP','',
      'RESULT: widening the candidate graph and doubling conservative labeled data did NOT improve the tested MLP. Compared with the old .50 MLP, the new .30 MLP has more FP, more FN, more IDSW/Frag and lower IDF1/HOTA in these development windows. Keep the previous controls; do not deploy this .30 model as an improvement.',
      '', 'PROTOCOL',
      'Same seven inspected MOT17 half-validation windows, 2652 frames. Seven old scene-disjoint folds retained: four train scenes, two validation scenes, one outer-test scene. Model weights/scalers/early stopping/cutoffs never select on outer-test labels or metrics. However .30 was chosen after all-scene development diagnostics; this is not prospective independent validation.',
      'Detector, input frames, high-stage association, active low IoU .50, birth .70, first-frame activation, Kalman state/Q/R, retention and raw output unchanged. Only lost-recovery candidate floor is broadened .50 -> .30.',
      'Candidate graph context affects the two IoU margin features. Thus graph exposure also changes those inputs. All15 current features plus the same five-observation history remain causal and GT-free.',
      'Same 2177-parameter MLP architecture and prescribed training hyperparameters/seed schedule as previous pilot. Seven NEW .30 models trained, with validation-pair F0.5 cutoffs from .30/.40/.50/.60/.70/.80/.90/.95. Matched IoU_tuned uses same inner-validation pairs and cutoff grid.',
      f'Conservative usable labels {data["usable_labels"]}: {data["positive"]} positive / {data["negative"]} negative, up from517 (325/192). Collection replays exactly reproduce the no-recovery control. Labels remain benchmark geometry/ownership supervision, not a perfect physical identity oracle.',
      'Frozen MLP .30: original .50-trained checkpoint, original scaler/cutoff, no retraining; evaluated on broader candidate/context distribution. Previous MLP .50: exact replay of the old learned result.',
      '', 'FULL-SEQUENCE RESULTS',
      'method | FP | FN | IDSW | Frag | IDF1 | HOTA']
    for m,label in zip(METHODS,LABELS):
        q=select(combined,variant=m);lines.append(label+' | '+' | '.join(f'{float(q[k]):.4f}' if k in ['IDF1','HOTA'] else q[k] for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
    reference=select(combined,variant='mlp050_replay');new=select(combined,variant='mlp030')
    lines+=['','NEW MLP .30 MINUS PREVIOUS MLP .50']
    for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:lines.append(k+': '+f'{float(new[k])-float(reference[k]):+.6f}')
    lines+=['','FIXED-COHORT ID RECOVERY',
      'Same233 baseline-anchored low-visibility events. First post-gap match within up to5 consecutive valid/visible frames; no-anchor outcomes stay in denominator. Low visibility is not necessarily complete invisibility.',
      'method | same ID /233 | same-ID % | different ID | no post match | no anchor']
    for m,label in zip(METHODS,LABELS):
        q=select(recovery,variant=m,gap_band='ALL');lines.append(f'{label} | {q.get("same_ID",0)}/233 | {q["same_ID_pct"]:.2f} | {q.get("different_ID",0)} | {q.get("no_post_match",0)} | {q.get("no_anchor",0)}')
    lines+=['','SELECTED-RECOVERY EVALUATOR LABELS (own trajectories, not paired causal event counts)']
    for m,v in stagecounts.items():lines.append(m+': '+str(dict(v)))
    lines+=['','TRAINING BY OUTER FOLD','outer-test scene | training pairs | validation pairs | MLP threshold | IoU tuned threshold | best epoch']
    for q in training:lines.append(' | '.join(q[k] for k in ['test_scene','train_pairs','validation_pairs','threshold','iou_tuned_threshold','best_epoch']))
    lines+=['','EXPLORATORY PAIRED WHOLE-SCENE BOOTSTRAP',
      '5000 resamples of fixed cross-fitted scene predictions, seed20261124. Recombine Identity counts and HOTA alpha-level sufficient statistics. No chunk-score averaging or retraining in resamples. Seven shared-training folds/previously inspected scenes limit interpretation; no significance/generalization claim.',
      'new minus reference | metric | observed delta | percentile95% interval']
    for q in ci:
        if q['metric'] in ['IDF1','HOTA','same_ID_pp']:lines.append(f'{q["variant"]} - {q["reference"]} | {q["metric"]} | {q["observed_delta"]:+.4f} | [{q["CI_low"]:+.4f}, {q["CI_high"]:+.4f}]')
    lines+=['','INTERPRETATION',
      'Plain .30 recovery gains observations but adds many FP. A validation-tuned .30 IoU control outperforms the new MLP .30 in aggregate FP/FN/IDSW/Frag/IDF1/HOTA here. Neural scoring has not shown an advantage at this broader gate.',
      'The frozen .50 MLP degrades on the .30 graph, consistent with sensitivity to extra candidates/context distribution. Retraining doubles labels but does not remove the tradeoff. This does NOT establish that more data is harmful or that neural association is inherently unsuitable.',
      'New-vs-old MLP combines candidate/context change, training-data change and cutoff re-selection. No single cause is isolated by that comparison alone. Scaler/optimization controls and exact frozen replays passed, but learned input separability, label quality and rollout distribution remain open.',
      'Recommended next: keep .50 models and no-recovery control frozen; audit misclassified hard negatives/ambiguous histories, then test one appearance-feature addition on a fixed graph and the same scene folds. Do not widen retention/birth rules or add a larger GRU simultaneously.',
      '', 'မြန်မာလို လွယ်လွယ်ရှင်းပြချက်',
      'ဒီစမ်းသပ်မှုမှာ recovery candidate IoU gate ကို 0.50 မှ 0.30 သို့ ဖြေလျှော့ပြီး MLP အသစ်ကို တကယ် retrain လုပ်ထားပါတယ်။ Training labels က ၅၁၇ မှ ၁,၀၃၈ သို့ တိုးပါတယ်။ Model architecture နဲ့ training hyperparameters ကို တူအောင်ထားပါတယ်။',
      'နည်းလမ်း ၇ မျိုးကို scene ၇ ခု၊ frames ၂,၆၅၂ ခုမှာ စစ်ထားပါတယ်။ အရင် .50 MLP ကို အရင် graph မှာ ပြန် run ရင် output အတိအကျတူပါတယ်။ ဒါကြောင့် ယခင်ရလဒ်နဲ့ နှိုင်းယှဉ်တဲ့ control မှန်ကြောင်း စစ်ထားပါတယ်။',
      'Candidate ပိုများလာတာနဲ့ အဖြေမှန်တချို့ ပိုပါလာပေမယ့် မှားချိတ်နိုင်တဲ့ pairs လည်း များလာပါတယ်။ ဒီစမ်းသပ်မှုမှာ MLP အသစ်က အဲဒီ negatives တွေကို လုံလောက်အောင် မခွဲနိုင်သေးပါ။ ဒါက ဖြစ်နိုင်တဲ့ရှင်းပြချက်ဖြစ်ပြီး အကြောင်းရင်းတစ်ခုတည်းလို့ အတည်မပြုပါ။',
      'ရလဒ်အရ အသစ် .30 MLP က ယခင် .50 MLP ထက် FP ၃၆၂ ခု၊ FN ၄၂ ခု၊ IDSW ၆၈ ခု၊ Frag ၃၄ ခု ပိုများပါတယ်။ IDF1 နဲ့ HOTA လည်း နိမ့်ပါတယ်။ ဒါကြောင့် model အသစ်ကို ပိုကောင်းတဲ့ model အဖြစ် မရွေးပါ။',
      'နောက်အဆင့်မှာ gate ကို ထပ်လျှော့မယ့်အစား fixed graph ပေါ်မှာ appearance feature တစ်ခု ထည့်ခြင်းကို သီးခြားစမ်းတာ ပိုသင့်ပါတယ်။ ဒါမှ လူအချင်းချင်း နေရာနီးနေပေမယ့် ဘယ်သူလဲ ခွဲဖို့ အချက်အလက် ထပ်ရနိုင်သလား စစ်နိုင်ပါမယ်။',
      '', '교수님께 설명하기',
      '“후보 IoU 기준을0.50에서0.30으로 낮추고, 늘어난 pair로 같은 MLP를 다시 학습했습니다. 학습 pair는517개에서1038개로 늘었지만, 기존0.50 MLP보다 전체 결과가 좋아지지 않았습니다. 잘못된 후보도 함께 늘었고, 같은0.30 gate의 tuned IoU보다도 좋은 결과를 얻지 못했습니다. 다음에는 gate를 고정하고 appearance 정보의 효과를 따로 확인하려고 합니다.”',
      '', 'REPRODUCE FROM EXISTING WORKSPACE',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_iou030/prepare.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_iou030/run.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_iou030/verify.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_iou030/analyse.py']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n');plot(combined,recovery)

def plot(combined,recovery):
    os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False});fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained');short=['None','IoU .30','.30 LAP','.30 tuned','Frozen MLP','MLP .30','MLP .50']
    for ax,key in zip(axes.flat,['FP','FN','IDSW','Frag','IDF1','HOTA']):
        vals=[float(select(combined,variant=m)[key]) for m in METHODS];ax.bar(range(7),vals,color=COLORS);ax.set_xticks(range(7),short,rotation=35,ha='right');ax.set_ylim(0,max(vals)*1.17);ax.set_title(key+(' ↑' if key in ['IDF1','HOTA'] else ' ↓'));ax.yaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,f'{v:.3f}' if key in ['IDF1','HOTA'] else f'{int(v):,}',ha='center',fontsize=9)
    fig.suptitle('Broader IoU .30 recovery: matched controls and retrained MLP',fontsize=18,weight='bold');fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
    curves=read('training_curves.csv');fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for q in read('training_summary.csv'):
        rr=[v for v in curves if v['test_scene']==q['test_scene']];axes[0].plot([int(v['epoch']) for v in rr],[float(v['unweighted_validation_BCE']) for v in rr],label=q['test_scene'][6:8])
    axes[0].set(xlabel='Epoch',ylabel='Inner-validation BCE',title='Seven training folds');axes[0].legend(fontsize=8)
    bands=['01_02','03_05','06_15','16_30','31_plus']
    for method,label,color in zip(METHODS,LABELS,COLORS):axes[1].plot(range(5),[select(recovery,variant=method,gap_band=b)['same_ID_pct'] for b in bands],'o-',label=label,color=color)
    axes[1].set(xticks=range(5),xticklabels=['1–2','3–5','6–15','16–30','31+'],ylim=(0,105),xlabel='Low-visibility run (frames)',ylabel='Same-ID return (%)',title='Fixed baseline cohort:233 events');axes[1].legend(fontsize=8)
    fig.savefig(OUT/'training_and_recovery.png',dpi=180);plt.close(fig)

def main():
    source=inspect.getsource(old.main)
    before="[('mlp','none'),('gru','none'),('mlp','iou_cardinal'),('gru','iou_cardinal'),('mlp','iou_tuned'),('gru','iou_tuned'),('gru','mlp')]"
    after="[('mlp030','none'),('mlp030','iou030_cardinal'),('mlp030','iou030_tuned'),('mlp030','frozen_mlp030'),('mlp030','mlp050_replay'),('frozen_mlp030','mlp050_replay'),('iou030_cardinal','none'),('iou030_lap','iou030_cardinal'),('iou030_tuned','iou030_cardinal')]"
    assert source.count(before)==1;source=source.replace(before,after)
    start=source.index('    # Pair metrics');end=source.index('    report(',start)
    source=source[:start]+'''    pairrows=read('outer_pair_predictions.csv');pairstats=[]
    for scene in scenes:
        rr=[q for q in pairrows if q['sequence']==scene];score=np.array([float(q['score']) for q in rr]);labels=np.array([int(q['label']) for q in rr]);threshold=float(rr[0]['threshold'])
        pairstats.append(dict(sequence=scene,model='mlp030',threshold=threshold,**pair_stats(score,labels,threshold)))
    write('outer_pair_metrics.csv',pairstats)
'''+source[end:]
    source=source.replace('all_48_metric_rows_reverified','all_56_metric_rows_reverified')
    ns=dict(old.__dict__);ns.update(HERE=HERE,OUT=OUT,METHODS=METHODS,report=report030,read=read,write=lambda name,rows: c.c.write(OUT/name,rows) if rows else (OUT/name).write_text(''));(HERE/'analysis_adapter.py').write_text(source);exec(compile(source,str(HERE/'analysis_adapter.py'),'exec'),ns);ns['main']()
if __name__=='__main__':main()

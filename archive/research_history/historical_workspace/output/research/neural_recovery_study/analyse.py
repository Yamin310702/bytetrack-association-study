"""Full tracking/re-link evaluation, paired scene uncertainty, small-data diagnostics."""
import csv,importlib.util,json,os,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import runtime as n
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';c=n.c
spec=importlib.util.spec_from_file_location('neural_audit_helpers',HERE.parent/'coverage_recovery_audit/run.py');a=importlib.util.module_from_spec(spec);sys.modules[spec.name]=a;spec.loader.exec_module(a)
METHODS=['none','iou_cardinal','iou_lap050','iou_tuned','mlp','gru'];REPS=5000
LABELS={'none':'No recovery','iou_cardinal':'IoU recovery','iou_lap050':'IoU + LAP (.50)','iou_tuned':'IoU tuned (inner val)','mlp':'MLP recovery','gru':'GRU recovery'}
COLORS=['#2463A0','#A2AEBB','#C1CAD3','#138578','#8268AD','#D3923D']
def read(name):return list(csv.DictReader((OUT/name).open()))
def write(name,rows):
    if rows:c.c.write(OUT/name,rows)
    else:(OUT/name).write_text('')
def select(rows,**values):return next(q for q in rows if all(q[k]==v for k,v in values.items()))
def num(q,k):return int(q.get(k) or 0)

def pair_stats(scores,y,threshold):
    yes=scores>=threshold;tp=int(np.sum(yes&(y==1)));fp=int(np.sum(yes&(y==0)));fn=int(np.sum(~yes&(y==1)));tn=int(np.sum(~yes&(y==0)));pos=int(y.sum());neg=len(y)-pos
    auc=(float(rankdata(scores)[y==1].sum())-pos*(pos+1)/2)/(pos*neg) if pos and neg else None
    return dict(N=len(y),TP=tp,FP=fp,FN=fn,TN=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),F1=2*tp/max(1,2*tp+fp+fn),F05=1.25*tp/max(1,1.25*tp+.25*fn+fp),AUROC=auc)

def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());scenes=list(split);rawmetrics=read('metrics.csv');refs={(q['sequence'],q['variant']):q for q in rawmetrics};cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=METHODS,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg)
    prior=list(csv.DictReader((HERE.parent/'coverage_recovery_audit/results/recovery_events.csv').open()))
    cohort={(q['sequence'],int(q['gt_id']),int(q['start_frame']),int(q['end_frame'])) for q in prior if q['kind']=='visibility_lt_030' and q['variant']=='priority_fused_lap' and q['anchor_available']=='True'};assert len(cohort)==233
    selected=read('selected_recoveries.csv');byseq=defaultdict(list)
    for q in selected:byseq[q['sequence'],q['variant']].append(q)
    hstore={};counts={};cohort_counts=defaultdict(Counter);relink=[];stages=[];stagecounts=defaultdict(Counter)
    for scene,info in split.items():
        gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)];bygt=defaultdict(dict)
        for q in gt:bygt[int(q[1])][int(q[0])]=float(q[8])
        for method in METHODS:
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');matches=[{} for _ in range(info['validation_frames'])];bytrack={}
            def observe(frame,tid,gid,overlap,sw):matches[frame-1][gid]=(tid,overlap,sw);bytrack[frame,tid]=(gid,overlap,sw)
            metrics[0].observe_match=observe;clear=metrics[0].eval_sequence(data);hota=metrics[1].eval_sequence(data);identity=a.identity_eval(data);hstore[method,scene]=hota
            q=refs[scene,method]
            for k,field in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW'),('Frag','Frag')]:assert int(q[k])==int(clear[field])
            assert abs(float(q['IDF1'])-100*identity['IDF1'])<1e-8 and abs(float(q['HOTA'])-100*float(np.mean(hota['HOTA'])))<1e-8
            counts[method,scene]=dict(FP=int(q['FP']),FN=int(q['FN']),IDSW=int(q['IDSW']),Frag=int(q['Frag']),IDTP=identity['IDTP'],IDFP=identity['IDFP'],IDFN=identity['IDFN'])
            events_byframe=defaultdict(list)
            for e in byseq[scene,method]:events_byframe[int(e['frame'])].append(e)
            owners={}
            for frame,matched in enumerate(matches,1):
                for e in events_byframe[frame]:
                    tid=int(e['track_id']);hit=bytrack.get((frame,tid));prior_owner=owners.get(tid);kept=tid in data['original_tracker_ids'][frame-1]
                    outcome='ignored' if not kept else 'CLEAR_FP' if hit is None else 'unanchored_TP' if prior_owner is None else 'same_previous_GT' if prior_owner==hit[0] else 'cross_GT_owner_change'
                    stages.append(dict(e,outcome=outcome,previous_GT=prior_owner if prior_owner is not None else '',current_GT=hit[0] if hit else '',current_IDSW=hit[2] if hit else ''));stagecounts[method][outcome]+=1
                owners.update({tid:gid for gid,(tid,_,_) in matched.items()})
            for s,gid,start,end in sorted(cohort):
                if s!=scene:continue
                anchor=matches[start-2].get(gid);found=None;window=0
                for frame in range(end+1,min(end+6,info['validation_frames']+1)):
                    if frame not in bygt[gid] or bygt[gid][frame]<.3:break
                    window+=1
                    if found is None and gid in matches[frame-1]:found=(frame,matches[frame-1][gid][0])
                outcome='no_anchor' if anchor is None else 'no_post_match' if found is None else 'same_ID' if anchor[0]==found[1] else 'different_ID'
                cohort_counts[scene,method]['events']+=1;cohort_counts[scene,method][outcome]+=1
                relink.append(dict(sequence=scene,variant=method,gt_id=gid,start_frame=start,end_frame=end,gap=end-start+1,gap_band=a.gapband(end-start+1),outcome=outcome,anchor_ID=anchor[0] if anchor else '',first_post_ID=found[1] if found else '',post_window_frames=window))
            print(scene,method,'full-sequence metrics and fixed-cohort re-link verified',flush=True)
    write('relink_events.csv',relink);write('selected_recovery_outcomes.csv',stages);write('selected_outcome_summary.csv',[dict(variant=m,**v,total_selected=sum(v.values())) for m,v in stagecounts.items()])
    groups=defaultdict(Counter)
    for q in relink:
        for band in ['ALL',q['gap_band']]:groups[q['variant'],band]['events']+=1;groups[q['variant'],band][q['outcome']]+=1
    recovery=[dict(variant=m,gap_band=b,**v,same_ID_pct=100*v['same_ID']/v['events']) for (m,b),v in groups.items()]
    for q in recovery:assert q['events']==sum(q.get(k,0) for k in ['same_ID','different_ID','no_anchor','no_post_match'])
    write('relink_summary.csv',recovery)
    rng=np.random.default_rng(20261124);keys=['FP','FN','IDSW','Frag','IDF1','HOTA','same_ID_pp'];draws={m:np.empty((REPS,len(keys))) for m in METHODS}
    for j in range(REPS):
        draw=rng.integers(0,7,7)
        for method in METHODS:
            rr=[counts[method,scenes[i]] for i in draw];tp=sum(q['IDTP'] for q in rr);fp=sum(q['IDFP'] for q in rr);fn=sum(q['IDFN'] for q in rr);h=metrics[1].combine_sequences({str(k):hstore[method,scenes[i]] for k,i in enumerate(draw)})
            ev=sum(cohort_counts[scenes[i],method]['events'] for i in draw);same=sum(cohort_counts[scenes[i],method]['same_ID'] for i in draw)
            draws[method][j]=[sum(q[k] for q in rr) for k in keys[:4]]+[200*tp/(2*tp+fp+fn),100*float(np.mean(h['HOTA'])),100*same/ev]
    ci=[]
    for new,old in [('mlp','none'),('gru','none'),('mlp','iou_cardinal'),('gru','iou_cardinal'),('mlp','iou_tuned'),('gru','iou_tuned'),('gru','mlp')]:
        for j,k in enumerate(keys):
            lo,hi=np.percentile(np.subtract(draws[new][:,j],draws[old][:,j]),[2.5,97.5]);delta=(select(recovery,variant=new,gap_band='ALL')['same_ID_pct']-select(recovery,variant=old,gap_band='ALL')['same_ID_pct']) if k=='same_ID_pp' else float(refs['COMBINED_SEQ',new][k])-float(refs['COMBINED_SEQ',old][k])
            ci.append(dict(variant=new,reference=old,metric=k,observed_delta=delta,CI_low=lo,CI_high=hi,includes_zero=bool(lo<=0<=hi),replicates=REPS,unit='paired_whole_scene_fixed_OOF_predictions'))
    write('bootstrap_CI.csv',ci);np.savez_compressed(OUT/'bootstrap_draw_metrics.npz',**draws)
    # Pair metrics are secondary: these pairs came from no-recovery rollouts, not learned closed loop.
    pairrows=read('outer_pair_predictions.csv');pairstats=[]
    for method in ['mlp','gru']:
        for scene in scenes:
            rr=[q for q in pairrows if q['model']==method and q['sequence']==scene];score=np.array([float(q['score']) for q in rr]);y=np.array([int(q['label']) for q in rr]);threshold=float(rr[0]['threshold'])
            pairstats.append(dict(sequence=scene,model=method,threshold=threshold,**pair_stats(score,y,threshold)))
    write('outer_pair_metrics.csv',pairstats)
    report(recovery,ci,stagecounts)
    checks=json.loads((OUT/'verification_checks.json').read_text());checks.update(all_48_metric_rows_reverified=True,fixed_recovery_cohort=233,all_recovery_denominators_verified=True,bootstrap_replicates=REPS,bootstrap_limit='Exploratory resampling of fixed cross-fitted outputs; folds share training data, no retraining in resamples, no selection-bias correction or unseen-validation claim.')
    (OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2));c.m.verify_frozen_sources();print('NEURAL PILOT ANALYSIS COMPLETE',flush=True)

def report(recovery,ci,stagecounts):
    combined=read('combined_metrics.csv');inventory=read('data_inventory.csv');training=read('training_summary.csv');data=json.loads((OUT/'data_checks.json').read_text());official=next(q for q in csv.DictReader((n.r.x.OUT/'combined_metrics.csv').open()) if q['variant']=='official_reference')
    lines=['MLP / GRU LEARNED RECOVERY — FIRST SMALL-DATA PILOT','',
      'Result: MLP and GRU were actually trained and evaluated in closed-loop tracking. Neither improves overall IDF1/HOTA over the no-recovery baseline. Both reduce false positives/ID switches relative to broad IoU recovery, but a validation-tuned IoU control is competitive. Do not claim a neural-method breakthrough.',
      '', 'WHAT WAS BUILT',
      'Pretrained MOT YOLOX detections -> unchanged OpenCV Kalman prediction -> leftover-low lost-track candidates -> MLP or GRU association score -> cost-limited LAP assignment with an unmatched option.',
      'Only the lost recovery scorer changes. The network does not predict arbitrary global ID classes. It scores a candidate track/box pair. It does not replace YOLO or Kalman motion prediction.',
      'Eligible graph remains low-score .10<=score<.60, predicted IoU>=.50, confirmed lost tracks within the same retention buffer. Proper tracks outside this graph cannot be recovered by the network.',
      'MLP: 15 current pair features + same five-step 6D observed history flattened + padding mask; 50 ->32 ReLU->16 ReLU->1 logit. 2177 trainable parameters.',
      'GRU: the same five-step 6D observed history -> single GRU hidden16; concatenate the same 15 current pair features ->16 ReLU->1 logit. 1681 parameters. Same input information, not parameter-matched.',
      'Features: IoU, normalized displacement/size change, detection confidence, gap/last-high age, Kalman covariance/motion, row/column IoU margins and past observed geometry/scores. No GT IDs/visibility/current truth/future observations enter runtime.',
      '', 'DATA AND SPLITS',
      f'Total {data["candidates"]} eligible candidate-pair observations under frozen no-recovery rollouts. Conservative usable labels: {data["usable_labels"]} ({data["positive"]} positive / {data["negative"]} negative). Ambiguous GT overlaps, ignored overlaps and inconsistent/unobserved source ownership excluded.',
      'Each outer fold holds out one entire scene for evaluation. Of the remaining six scenes, two predefined cyclic scenes validate and four train. Scalers, gradients, early stopping and score thresholds use only inner train/validation scenes.',
      'All seven scenes were inspected during prior research. This is retrospective cross-scene validation, NOT new independent validation. The frozen detector checkpoint was not trained here.',
      'Labels use last earlier CLEAR GT ownership, requiring the last actual observation to have matched that GT and recent source ownership to be consistent. Unique GT support of the candidate gives positive/negative label; no valid GT support is negative. These are benchmark-association labels, not perfect physical identity.',
      'Source candidate trajectories are no-recovery rollouts, whereas learned recovery changes future track states. This collection/closed-loop distribution difference is a limitation.',
      'scene | usable positive | usable negative']
    for q in inventory:lines.append(q['sequence']+' | '+str(num(q,'positive'))+' | '+str(num(q,'negative')))
    lines+=['','TRAINING',
      '14 real model checkpoints: MLP and GRU for seven folds. CPU PyTorch, one prescribed seed per fold/model. AdamW lr=.001, weight decay=.001, batch64, up to200 epochs, validation-BCE early stopping patience30. Training class weights computed from training data only.',
      'Thresholds .50/.60/.70/.80/.90/.95 selected by inner validation-pair F0.5; ties choose higher threshold. IoU_tuned gets the SAME candidate-validation criterion. Sigmoid outputs are association scores, not calibrated identity probabilities.',
      'Fold | MLP threshold / best epoch | GRU threshold / best epoch']
    for scene in [q['sequence'] for q in inventory]:
        m=select(training,test_scene=scene,model='mlp');g=select(training,test_scene=scene,model='gru');lines.append(f'{scene} | {m["threshold"]} / {m["best_epoch"]} | {g["threshold"]} / {g["best_epoch"]}')
    lines+=['','FULL TRACKING RESULTS — 2652 frames / seven outer-test scene predictions combined',
      'No recovery and IoU cardinal controls reproduce archived outputs byte-for-byte in all seven scenes. IoU+LAP(.50) isolates assignment objective; IoU_tuned isolates validation-based score filtering. Neural methods use the same LAP unmatched mechanism.',
      'method | FP | FN | IDSW | Frag | IDF1 | HOTA']
    for q in combined+[official]:lines.append(q['variant']+' | '+' | '.join(f'{float(q[k]):.4f}' if k in ['IDF1','HOTA'] else q[k] for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
    lines+=['Official is a frozen external reference, not a learned OOF variant. None of these rows is a claimed leaderboard reproduction of a new method.',
      '', 'FIXED BASELINE-ANCHORED LOW-VISIBILITY EVENTS',
      'Same 233 baseline-anchored events for all methods. First post-gap CLEAR match within up to five consecutive valid/visible frames; first wrong-ID return remains different-ID. No-anchor treatments remain in the denominator. GT missing gaps are not called occlusion.',
      'method | same ID /233 | same-ID % | different ID | no post match | no anchor']
    for method in METHODS:
        q=select(recovery,variant=method,gap_band='ALL');lines.append(f'{method} | {q.get("same_ID",0)}/233 | {q["same_ID_pct"]:.2f} | {q.get("different_ID",0)} | {q.get("no_post_match",0)} | {q.get("no_anchor",0)}')
    lines+=['','SELECTED LEARNED/IoU-LAP RECOVERY OUTCOMES (each method own trajectory; fewer selections can reduce both TP and FP)']
    for m,v in stagecounts.items():lines.append(m+': '+str(dict(v)))
    lines+=['','EXPLORATORY PAIRED SCENE BOOTSTRAP',
      '5000 paired complete-scene resamples, seed20261124. Recombine ID counts and HOTA alpha-level TP/FP/FN/AssA; no chunk/scene score averaging. Fixed OOF predictions only; folds share training scenes and no model is retrained in bootstrap. Intervals are descriptive, not independent generalization evidence.',
      'new minus reference | metric | delta | 95% percentile interval']
    for q in ci:
        if q['metric'] in ['IDF1','HOTA','same_ID_pp']:lines.append(f'{q["variant"]} - {q["reference"]} | {q["metric"]} | {q["observed_delta"]:+.4f} | [{q["CI_low"]:+.4f}, {q["CI_high"]:+.4f}]')
    lines+=['','WHAT THIS DOES / DOES NOT SHOW',
      'This implements the professor direction: a trained neural tracking-association component, with unchanged pretrained detector and Kalman predictor. It verifies a working learned baseline, not a new detector or end-to-end learned tracker.',
      'Small data (only517 labeled pairs; some training folds have only120 pairs), strong scene/class imbalance, ambiguous crowded GT excluded, fixed IoU .50 candidate graph, and no-recovery collection can all limit performance. These are diagnosed limitations; their individual causal contribution is not proven.',
      'MLP/GRU reduce FP/IDSW versus permissive IoU recovery, but do not beat no-recovery control in IDF1/HOTA and do not establish a consistent advantage over tuned IoU. Neural networks are not automatically better. Single-seed training and no independent data limit comparisons.',
      'Keep the unchanged control. Next useful work is a larger training-only association dataset with hard negatives and clear ownership labels, then fixed protocol/multi-seed evaluation. Do not tune on these outer-test metrics or simply widen low-score births.',
      '', 'မြန်မာလို လွယ်လွယ်ရှင်းပြချက်',
      'Professor အကြံပေးတဲ့အတိုင်း tracking အပိုင်းမှာ neural network ပါတဲ့ စမ်းသပ်မှုကို တကယ် train လုပ်ပြီး စစ်ထားပါတယ်။ MLP နဲ့ GRU နှစ်မျိုးလုံးကို စမ်းထားတာပါ။ YOLO ကို ပြန် train လုပ်ထားတာ မဟုတ်ပါ။ Kalman prediction ကိုလည်း မပြောင်းပါ။',
      'Network ကို “ဒီ track နဲ့ ဒီ box ကို ချိတ်သင့်သလား” ဆိုတဲ့ score ထုတ်ခိုင်းပါတယ်။ GT ID ကို input ထဲ မထည့်ပါ။ GT က training label နဲ့ offline evaluation အတွက်သာ ဖြစ်ပါတယ်။',
      'MLP က လက်ရှိ pair အချက်အလက် ၁၅ မျိုးနဲ့ အတိတ် observations ၅ ခုကို တစ်တွဲတည်းယူပါတယ်။ GRU က အတိတ် observations တူတူကို sequence အဖြစ် ဖတ်ပြီး လက်ရှိ pair အချက်အလက်နဲ့ ပေါင်းပါတယ်။ Model နှစ်ခုရတဲ့ input information တူပါတယ်။',
      'Scene တစ်ခုကို test အဖြစ်ချန်ပြီး ကျန် scene ခြောက်ခုထဲက လေးခုနဲ့ train၊ နှစ်ခုနဲ့ validation လုပ်ပါတယ်။ ဒီအတိုင်း fold ၇ ခု စမ်းထားပါတယ်။ Test scene ရဲ့ labels ကို weights၊ scaler၊ epoch သို့မဟုတ် threshold ရွေးဖို့ မသုံးပါ။ ဒါပေမယ့် ဒီ scene တွေကို ယခင် research မှာ ကြည့်ထားပြီးသားဖြစ်လို့ လုံးဝမမြင်ဖူးတဲ့ independent validation လို့ မခေါ်ပါ။',
      'အသုံးပြုနိုင်တဲ့ labelled pairs က ၅၁၇ ခုသာရှိပါတယ်။ Frame အများကြီးရှိတာနဲ့ recovery သင်ပေးနိုင်တဲ့ labels အများကြီးရှိတာ မတူပါ။ အချို့ training folds မှာ pairs ၁၂၀ ခုသာရှိလို့ neural model အတွက် data နည်းလွန်းနိုင်ပါတယ်။',
      'ရလဒ်အရ MLP/GRU က ရိုးရိုး IoU recovery ထက် FP နဲ့ ID switches လျော့လာပေမယ့် recovery မထည့်တဲ့ control ထက်တော့ IDF1/HOTA မမြင့်သေးပါ။ Validation နဲ့ threshold ရွေးထားတဲ့ IoU ကိုလည်း အမြဲမကျော်နိုင်ပါ။',
      'ဒါကြောင့် “neural tracking component တည်ဆောက်ပြီး စမ်းသပ်နိုင်ပြီ” လို့ ပြောနိုင်ပါတယ်။ “MLP/GRU သုံးလို့ research ပိုကောင်းသွားပြီ” လို့ မပြောသင့်သေးပါ။',
      '', '교수님께 설명하기',
      '“말씀하신 대로 recovery 매칭 부분에 MLP와 GRU를 넣고 실제로 학습했습니다. 검출기와 Kalman Filter는 유지했습니다. 장면별로 학습·검증·평가를 분리했고, 정답은 학습 label과 평가에만 사용했습니다. 두 모델은 단순 IoU recovery보다 FP와 ID switch를 줄였지만, recovery가 없는 기준 모델의 IDF1과 HOTA를 넘지는 못했습니다. 유효한 학습 pair가 517개뿐이라, 먼저 학습 데이터와 후보 구성의 한계를 더 확인하려고 합니다.”',
      '', 'REPRODUCE FROM WORKSPACE',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_study/prepare.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_study/run.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_study/verify.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_recovery_study/analyse.py']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n');plots(combined,inventory,training,recovery)

def plots(combined,inventory,training,recovery):
    os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl'
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    for ax,key in zip(axes.flat,['FP','FN','IDSW','Frag','IDF1','HOTA']):
        values=[float(select(combined,variant=m)[key]) for m in METHODS];ax.bar(range(6),values,color=COLORS);ax.set_xticks(range(6),['None','IoU','IoU LAP','IoU tuned','MLP','GRU'],rotation=30,ha='right');ax.set_ylim(0,max(values)*1.16);ax.set_title(key+(' ↑' if key in ['IDF1','HOTA'] else ' ↓'));ax.yaxis.set_major_locator(MaxNLocator(5));ax.yaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
        for i,v in enumerate(values):ax.text(i,v+max(values)*.02,f'{v:.3f}' if key in ['IDF1','HOTA'] else f'{int(v):,}',ha='center',fontsize=9)
    fig.suptitle('Trained MLP / GRU recovery: seven scene-held-out folds',fontsize=18,weight='bold');fig.savefig(OUT/'neural_tracking_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained');xx=np.arange(7);pos=[num(q,'positive') for q in inventory];neg=[num(q,'negative') for q in inventory]
    axes[0].bar(xx,pos,color='#138578',label='Positive');axes[0].bar(xx,neg,bottom=pos,color='#C46A79',label='Negative');axes[0].set_xticks(xx,[q['sequence'][6:8] for q in inventory]);axes[0].set(xlabel='MOT17 scene',ylabel='Usable labeled pairs',title='Only 517 usable pairs; scene imbalance');axes[0].legend()
    for i,(p,q) in enumerate(zip(pos,neg)):axes[0].text(i,p+q+3,str(p+q),ha='center')
    for m,color in zip(METHODS,COLORS):
        bands=['01_02','03_05','06_15','16_30','31_plus'];values=[select(recovery,variant=m,gap_band=b)['same_ID_pct'] for b in bands];axes[1].plot(range(5),values,'o-',label=LABELS[m],color=color)
    axes[1].set(xticks=range(5),xticklabels=['1–2','3–5','6–15','16–30','31+'],ylim=(0,105),xlabel='Low-visibility run (frames)',ylabel='Same-ID return (%)',title='Same fixed baseline cohort: 233 events');axes[1].legend(fontsize=8)
    fig.savefig(OUT/'data_and_recovery.png',dpi=180);plt.close(fig)
    curves=read('training_curves.csv');fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,kind in zip(axes,['mlp','gru']):
        for q in training:
            if q['model']!=kind:continue
            rr=[v for v in curves if v['model']==kind and v['test_scene']==q['test_scene']];ax.plot([int(v['epoch']) for v in rr],[float(v['unweighted_validation_BCE']) for v in rr],label=q['test_scene'][6:8])
        ax.set(xlabel='Epoch',ylabel='Inner validation BCE',title=kind.upper()+' (each line: outer scene fold)');ax.legend(fontsize=8,title='Held-out scene')
    fig.savefig(OUT/'training_validation_curves.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()

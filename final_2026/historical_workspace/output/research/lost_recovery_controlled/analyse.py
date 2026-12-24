"""Evaluate recovery on a fixed baseline-anchored cohort and paired scene bootstrap."""
import csv,importlib.util,json,os,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('lost_recovery_runner',HERE/'run.py');r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
spec=importlib.util.spec_from_file_location('lost_recovery_audit_helpers',ROOT/'coverage_recovery_audit/run.py');a=importlib.util.module_from_spec(spec);sys.modules[spec.name]=a;spec.loader.exec_module(a)
c=r.c
METHODS=list(r.CONFIGS)+['official_reference'];SEED=20261123;REPS=5000

def read(path):return list(csv.DictReader(path.open()))
def write(name,rows):
    if rows:c.c.write(OUT/name,rows)
    else:(OUT/name).write_text('')
def select(rows,**values):return next(q for q in rows if all(q[k]==v for k,v in values.items()))
def num(q,k):return int(q.get(k) or 0)
def fnum(q,k):return float(q.get(k) or 0)

def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());scenes=list(split)
    metrics_rows=read(OUT/'metrics.csv');refs={(q['sequence'],q['variant']):q for q in metrics_rows}
    associations=read(OUT/'recovery_associations.csv');old_events=read(ROOT/'coverage_recovery_audit/results/recovery_events.csv')
    # Predefined cohort: existing baseline anchors, never chosen using treatment outputs.
    fixed_cohort={(q['sequence'],q['kind'],int(q['gt_id']),int(q['start_frame']),int(q['end_frame'])) for q in old_events if q['variant']=='priority_fused_lap' and q['anchor_available']=='True'}
    fixed_visibility=sum(q[1]=='visibility_lt_030' for q in fixed_cohort);assert fixed_visibility==233
    cls,metric=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    data_cfg=cls.get_default_dataset_config();data_cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(r.CONFIGS),BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:v['validation_frames'] for s,v in split.items()})
    ds=cls(data_cfg)
    official_ds=a.dataset(cls,split,'official_reference')
    rows=[];hstore={};recovery=[];stage_rows=[];stage_counts=defaultdict(Counter);per_scene_cohort=defaultdict(Counter);fn_support=[]
    for scene,info in split.items():
        n=info['validation_frames'];gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
        bygt=defaultdict(dict)
        for q in gt:bygt[int(q[1])][int(q[0])]=float(q[8])
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,off=f['boxes'],f['offsets']
        support={}
        for frame,(start,end) in enumerate(zip(off[:-1],off[1:],strict=True),1):
            current=gt[gt[:,0]==frame];ov=a.iou(a.xyxy(current[:,2:6]),boxes[start:end,:4])
            for j,q in enumerate(current):support[frame,int(q[1])]=bool((ov[j]>=.5).any())
        event_templates=[]
        for gid,frames in bygt.items():
            for kind,bad in [('visibility_lt_030',{f:v<.3 for f,v in frames.items()}),('detector_support_dropout',{f:not support[f,gid] for f in frames})]:
                for start,end in a.bounded_runs(set(frames),bad):event_templates.append((kind,gid,start,end))
        for method in METHODS:
            dataset=official_ds if method=='official_reference' else ds
            raw=dataset.get_raw_seq_data('full_bytetrack' if method=='official_reference' else method,scene);data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
            matches=[{} for _ in range(n)];bytrack={}
            def observe(frame,tid,gid,iou,sw):matches[frame-1][gid]=(tid,iou,sw);bytrack[frame,tid]=(gid,iou,sw)
            metric[0].observe_match=observe;clear=metric[0].eval_sequence(data);hota=metric[1].eval_sequence(data);identity=a.identity_eval(data)
            hstore[method,scene]=hota
            row=dict(sequence=scene,variant=method,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDTP=identity['IDTP'],IDFP=identity['IDFP'],IDFN=identity['IDFN'],IDF1=100*identity['IDF1'],HOTA=100*float(np.mean(hota['HOTA'])))
            rows.append(row)
            if method!='official_reference':
                for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(row[k]-float(refs[scene,method][k]))<1e-8,(scene,method,k)
            no_support=0;supported=0
            for frame in range(1,n+1):
                for gid in map(int,data['original_gt_ids'][frame-1]):
                    if gid not in matches[frame-1]:
                        if support[frame,gid]:supported+=1
                        else:no_support+=1
            fn_support.append(dict(sequence=scene,variant=method,FN=row['FN'],no_support_at_010=no_support,supported_but_FN=supported))
            assert no_support+supported==row['FN']
            for e in associations:
                if e['sequence']!=scene or e['variant']!=method:continue
                frame,tid=int(e['frame']),int(e['track_id']);hit=bytrack.get((frame,tid))
                kept=tid in raw['tracker_ids'][frame-1] and tid in data['original_tracker_ids'][frame-1]
                outcome='ignored_by_preprocessing' if not kept else 'CLEAR_FP' if hit is None else 'CLEAR_TP_with_IDSW' if hit[2] else 'CLEAR_TP_without_IDSW'
                stage_counts[scene,method][outcome]+=1
                stage_rows.append(dict(e,outcome=outcome,GT_id=hit[0] if hit else '',GT_IoU=hit[1] if hit else ''))
            for kind,gid,start,end in event_templates:
                pre=start-1;post=end+1;anchor=matches[pre-1].get(gid);found=None;available=0
                for frame in range(post,min(post+5,n+1)):
                    if frame not in bygt[gid] or (kind=='visibility_lt_030' and bygt[gid][frame]<.3):break
                    available+=1
                    if found is None and gid in matches[frame-1]:found=(frame,matches[frame-1][gid][0])
                outcome='no_anchor' if anchor is None else 'no_post_match' if found is None else 'same_ID' if found[1]==anchor[0] else 'different_ID'
                fixed=(scene,kind,gid,start,end) in fixed_cohort
                recovery.append(dict(sequence=scene,variant=method,kind=kind,gt_id=gid,start_frame=start,end_frame=end,gap_frames=end-start+1,gap_band=a.gapband(end-start+1),gap_seconds=(end-start+1)/info['fps'],fixed_baseline_cohort=fixed,anchor_available=anchor is not None,anchor_ID=anchor[0] if anchor else '',first_post_detection_support=support[post,gid],post_window_frames=available,first_post_match_frame=found[0] if found else '',first_post_ID=found[1] if found else '',outcome=outcome))
                if fixed:
                    v=per_scene_cohort[scene,method,kind];v['events']+=1;v[outcome]+=1
            print(scene,method,'metric and recovery audit verified',flush=True)
    combined=[]
    for method in METHODS:
        rr=[q for q in rows if q['variant']==method];q=dict(sequence='COMBINED_SEQ',variant=method)
        for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:q[k]=sum(v[k] for v in rr)
        q['IDF1']=200*q['IDTP']/(2*q['IDTP']+q['IDFP']+q['IDFN']);h=metric[1].combine_sequences({s:hstore[method,s] for s in scenes});q['HOTA']=100*float(np.mean(h['HOTA']));combined.append(q)
        ref=select(read(r.x.OUT/'combined_metrics.csv'),variant='official_reference') if method=='official_reference' else refs['COMBINED_SEQ',method]
        for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']:assert abs(q[k]-float(ref[k]))<1e-8,(method,k)
    write('metrics_verified.csv',rows+combined);write('recovery_event_outcomes.csv',stage_rows);write('relink_events.csv',recovery)
    for (scene,method),v in list(stage_counts.items()):stage_counts['COMBINED_SEQ',method].update(v)
    write('recovery_event_summary.csv',[dict(sequence=s,variant=m,**v,selected=sum(v.values())) for (s,m),v in stage_counts.items()])
    for method in METHODS:
        rr=[q for q in fn_support if q['variant']==method];fn_support.append(dict(sequence='COMBINED_SEQ',variant=method,**{k:sum(q[k] for q in rr) for k in ['FN','no_support_at_010','supported_but_FN']}))
    write('FN_support_partition.csv',fn_support)
    groups=defaultdict(Counter)
    for e in recovery:
        if not e['fixed_baseline_cohort']:continue
        for scope in [e['sequence'],'COMBINED_SEQ']:
            for band in ['ALL',e['gap_band']]:
                v=groups[scope,e['variant'],e['kind'],band];v['events']+=1;v[e['outcome']]+=1
                if e['first_post_detection_support']:
                    v['detection_conditioned_events']+=1;v['conditioned_'+e['outcome']]+=1
                if e['post_window_frames']==5:v['full_window_events']+=1;v['full_window_'+e['outcome']]+=1
    relink=[dict(sequence=s,variant=m,kind=k,gap_band=b,**v,same_ID_rate_pct=100*v['same_ID']/v['events'],conditioned_same_ID_rate_pct=100*v['conditioned_same_ID']/v['detection_conditioned_events'] if v['detection_conditioned_events'] else '') for (s,m,k,b),v in groups.items()]
    for q in relink:assert q['events']==sum(q.get(k,0) for k in ['same_ID','different_ID','no_post_match','no_anchor'])
    write('relink_fixed_cohort.csv',relink)
    # Bootstrap exact full-sequence metric recombination; paired draws, no chunk means.
    rng=np.random.default_rng(SEED);keys=['FP','FN','IDSW','Frag','IDF1','HOTA','same_ID_recovery_pp'];dist={m:np.empty((REPS,len(keys))) for m in METHODS};lookup={(q['variant'],q['sequence']):q for q in rows}
    for j in range(REPS):
        draw=rng.integers(0,len(scenes),size=len(scenes))
        for method in METHODS:
            rr=[lookup[method,scenes[i]] for i in draw];tp=sum(q['IDTP'] for q in rr);fp=sum(q['IDFP'] for q in rr);fn=sum(q['IDFN'] for q in rr)
            h=metric[1].combine_sequences({str(k):hstore[method,scenes[i]] for k,i in enumerate(draw)})
            events=sum(per_scene_cohort[scenes[i],method,'visibility_lt_030']['events'] for i in draw);same=sum(per_scene_cohort[scenes[i],method,'visibility_lt_030']['same_ID'] for i in draw)
            dist[method][j]=[sum(q[k] for q in rr) for k in keys[:4]]+[200*tp/(2*tp+fp+fn),100*float(np.mean(h['HOTA'])),100*same/events]
    intervals=[];delta_rows=[];base=select(combined,variant='control')
    for method in METHODS:
        if method=='control':continue
        q=select(combined,variant=method);re=select(relink,sequence='COMBINED_SEQ',variant=method,kind='visibility_lt_030',gap_band='ALL');re0=select(relink,sequence='COMBINED_SEQ',variant='control',kind='visibility_lt_030',gap_band='ALL')
        for j,k in enumerate(keys):
            obs=(re['same_ID_rate_pct']-re0['same_ID_rate_pct']) if k==keys[-1] else q[k]-base[k]
            lo,hi=np.percentile(np.subtract(dist[method][:,j],dist['control'][:,j]),[2.5,97.5]);intervals.append(dict(variant=method,reference='control',metric=k,observed_delta=obs,CI_low=lo,CI_high=hi,includes_zero=bool(lo<=0<=hi),replicates=REPS,unit='paired_whole_scene'))
        delta_rows.append(dict(variant=method,**{k:q[k]-base[k] for k in keys[:-1]},same_ID_recovery_pp=re['same_ID_rate_pct']-re0['same_ID_rate_pct']))
    write('bootstrap_CI.csv',intervals);write('deltas_vs_control.csv',delta_rows);np.savez_compressed(OUT/'bootstrap_draw_metrics.npz',**dist)
    counters=read(OUT/'recovery_counters.csv');gate_rows=[]
    for method in r.CONFIGS:
        rr=[q for q in counters if q['variant']==method];eligible=sum(num(q,'iou_eligible_edges') for q in rr);blocked=sum(num(q,'gate_rejected_edges') for q in rr)
        gate_rows.append(dict(variant=method,iou_eligible_edges=eligible,gate_rejected_edges=blocked,rejected_pct=100*blocked/eligible if eligible else 0,selected=sum(num(q,'selected') for q in rr)))
    write('gate_summary.csv',gate_rows)
    report(combined,relink,intervals,gate_rows,stage_counts,fn_support)
    checks=json.loads((OUT/'checks.json').read_text());checks.update(all_metrics_reverified=True,all_FN_partitions_verified=True,fixed_baseline_visibility_events=233,all_recovery_denominators_verified=True,bootstrap_replicates=REPS,bootstrap_unit='whole_scene')
    (OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2));c.m.verify_frozen_sources()
    print('ALL ANALYSES COMPLETE',flush=True)

def report(combined,relink,intervals,gates,stage_counts,fn_support):
    keys=['FP','FN','IDSW','Frag','IDF1','HOTA'];lines=['CONTROLLED LOST-TRACK LOW-SCORE RECOVERY','',
 'Scope: same 7 inspected MOT17 half-validation windows / 2652 frames. Fixed cached detections, initialization, high-stage score fusion/LAP, active low matching, Kalman Q/R/state and output geometry.',
 'No new detector inference, training, appearance or birth/confirmation adjustment.',
 'Configurations: control=no low recovery; gap1_iou=one missed frame; buffer_iou=up to source FPS missed frames, IoU>=.50; buffer_Rnorm=same buffer/IoU plus R-normalized Euclidean gate; buffer_maha=same buffer/IoU plus Kalman innovation-covariance Mahalanobis gate.',
 'All added recoveries use only leftover .10<=score<.60 boxes and confirmed lost tracks unmatched by earlier stages. Active tracks get first access. The high-stage code is unchanged, but recovery can change future state and future high matches.',
 'Mahalanobis: d2=(z-H*x_pred)^T (H*P_pred*H^T+R)^(-1) (z-H*x_pred), using 2D centers, cutoff chi2(.95,2)=5.9915.',
 'Rnorm: ||center residual||^2 / mean(diag(R)) <=5.9915. It ignores prediction P. This is a scale-normalized Euclidean control, not a fixed pixel-radius test.',
 '', 'variant | FP | FN | IDSW | Frag | IDF1 | HOTA']
    for q in combined:lines.append(q['variant']+' | '+' | '.join(f'{q[k]:.4f}' if k in ['IDF1','HOTA'] else str(q[k]) for k in keys))
    lines+=['','GATE ACTIVITY','variant | IoU-eligible candidate edges | gate rejected | rejected % | recovery selections']
    for q in gates:lines.append(f'{q["variant"]} | {q["iou_eligible_edges"]} | {q["gate_rejected_edges"]} | {q["rejected_pct"]:.4f} | {q["selected"]}')
    lines+=['Edges repeat over frames and competing candidates; selections are observations, not unique people. Independent variants evolve differently, so their candidate totals need not be equal.',
      'Mahalanobis gate activity is measured directly; near-identical metrics do not prove covariance miscalibration. Existing IoU .50 eligibility plus larger predicted uncertainty can make the additional gate largely redundant.',
      '', 'RECOVERY ASSOCIATION OUTCOMES (exact CLEAR/preprocessing labels)']
    for method in r.CONFIGS:
        v=stage_counts['COMBINED_SEQ',method];lines.append(method+': '+str(dict(v)))
    lines+=['A geometric CLEAR TP without an immediate IDSW is not proof of globally correct identity; IDF1 and event re-link measures must also be checked.',
      '', 'FIXED BASELINE-ANCHORED LOW-VISIBILITY COHORT',
      '282 bounded visibility<.30 events exist. Primary cohort: 233 events anchored by the unchanged baseline immediately before the low-visibility run. The cohort is frozen before evaluating treatments. A treatment with no pre-gap anchor gets no_anchor, retained in the denominator.',
      'Use first post-gap CLEAR match within up to five consecutive valid/visible frames. A first wrong-ID return counts different_ID, even if the old ID returns later. Full-five-frame and first-post detection-conditioned subsets are in CSV.',
      'These are low-visibility run lengths, not necessarily full invisibility or track-lost durations. All actual recovery associations separately record their true missed_frames.',
      'variant | same ID / fixed events | same ID % | different ID | no post match | no anchor']
    for method in METHODS:
        q=select(relink,sequence='COMBINED_SEQ',variant=method,kind='visibility_lt_030',gap_band='ALL');lines.append(f'{method} | {q.get("same_ID",0)}/{q["events"]} | {q["same_ID_rate_pct"]:.2f} | {q.get("different_ID",0)} | {q.get("no_post_match",0)} | {q.get("no_anchor",0)}')
    lines+=['','Gap-specific rates, same fixed baseline cohort:']
    for band in ['01_02','03_05','06_15','16_30','31_plus']:
        qq=[select(relink,sequence='COMBINED_SEQ',variant=m,kind='visibility_lt_030',gap_band=band) for m in METHODS]
        lines.append(band+' (n='+str(qq[0]['events'])+'): '+', '.join(m+' '+f'{q["same_ID_rate_pct"]:.2f}%' for m,q in zip(METHODS,qq)))
    lines+=['','PAIRED SCENE BOOTSTRAP: 5000 draws, seed 20261123; exact IDF1 count/HOTA alpha-statistic recombination, no frame/chunk score averaging. Recovery is sum same-ID events / sum fixed-cohort events, not average scene rates. Only 7 previously inspected clusters; intervals exploratory, no independent validation or selection-bias correction.',
      'variant minus control | metric | delta | exploratory 95% percentile CI']
    for q in intervals:lines.append(f'{q["variant"]} | {q["metric"]} | {q["observed_delta"]:+.4f} | [{q["CI_low"]:+.4f}, {q["CI_high"]:+.4f}]')
    lines+=['','မြန်မာလို လွယ်လွယ်ရှင်းပြချက်',
      'စမ်းသပ်မှုတွင် detector နှင့် high-score matching code ကို မပြောင်းပါ။ Low-score boxes နဲ့ အရင်က ပျောက်နေတဲ့ confirmed track ကို ပြန်ချိတ်ခွင့်ပေးတဲ့ အဆင့်တစ်ခုကိုသာ ထည့်ပါတယ်။',
      'Control က recovery မထည့်တဲ့ လက်ရှိ tracker ဖြစ်ပါတယ်။ gap1 က လွတ်သွားတဲ့ frame တစ်ခုအထိ ပြန်ချိတ်ပါတယ်။ buffer က မူလ retention အတွင်းရှိ lost tracks အထိ ပြန်ချိတ်ပါတယ်။ Rnorm နဲ့ Mahalanobis က buffer recovery အပေါ် motion gate ထပ်တပ်ထားတာပါ။',
      'အကဲဖြတ်ရာမှာ FN လျော့တာတစ်ခုတည်းနဲ့ မဆုံးဖြတ်ပါ။ FP၊ ID switches၊ fragmentation၊ IDF1/HOTA နဲ့ event တူတူမှာ ID အဟောင်းပြန်ရမှုကို အတူကြည့်ရပါမယ်။',
      'ရလဒ်အရ recovery ကို ပိုခွင့်ပြုလိုက်တဲ့အခါ FN လျော့ပေမယ့် FP နှင့် ID switches တိုးပါတယ်။ IoU-only buffer recovery နဲ့ Mahalanobis recovery ရလဒ် နီးပါးတူနေတာကို gate rejection အရေအတွက်နဲ့ တွဲစစ်ထားပါတယ်။',
      'ဒီ Mahalanobis gate က covariance မသေချာမှုကို ထည့်တွက်ပေမယ့် ဘယ်လူရဲ့ box လဲဆိုတာ မသိနိုင်ပါ။ Lost track အတွက် covariance ကြီးလာရင် distance gate ဖြတ်နိုင်တဲ့ box ပိုများလာနိုင်ပါတယ်။ ဒါပေမယ့် ဒီရလဒ်တစ်ခုတည်းနဲ့ covariance မှားတယ်လို့ မဆိုလိုပါ။',
      'ဒီစမ်းသပ်ထားတဲ့ recovery နည်းလမ်းကို overall improvement အဖြစ် လက်မခံသေးပါ။ Control ကို baseline အဖြစ် ဆက်ထားပြီး recovery candidates များအကြား ဘယ်သူနဲ့ချိတ်ရမလဲ မသေချာတဲ့အခြေအနေကို နောက်ထပ် သီးခြားစစ်သင့်ပါတယ်။',
      '', 'RESEARCH CONCLUSION',
      'Lost low-score eligibility is a real mechanism for reducing missed observations, but these tested rules trade that recall for more false positives/identity damage. An uncertainty gate alone is not a solution in this implementation. Retain the unchanged baseline pending a targeted ambiguity/recovery analysis; do not deploy a treatment just because FN falls.',
      'Existing low-recovery and Mahalanobis mechanisms are verification/ablation, not a novelty claim.',
      '', 'Reproduce:',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/lost_recovery_controlled/run.py',
      '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/lost_recovery_controlled/analyse.py']
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    plot(combined,relink,gates)

def plot(combined,relink,gates):
    os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl'
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,ax=plt.subplots(1,3,figsize=(14,4.5),layout='constrained');colors=['#2463A0','#138578','#D48C32','#BB526A','#72559B','#555555']
    for q,color in zip(combined,colors):
        ax[0].scatter(q['FN'],q['FP'],color=color,s=60,label=q['variant']);ax[1].scatter(q['IDSW'],q['IDF1'],color=color,s=60)
    ax[0].set(xlabel='FN (lower is better)',ylabel='FP (lower is better)',title='A  Recall vs false positives');ax[0].legend(fontsize=8)
    ax[1].set(xlabel='ID switches (lower is better)',ylabel='IDF1 (higher is better)',title='B  Identity tradeoff')
    bands=['01_02','03_05','06_15','16_30','31_plus']
    for method,color in zip(METHODS,colors):
        rates=[select(relink,sequence='COMBINED_SEQ',variant=method,kind='visibility_lt_030',gap_band=b)['same_ID_rate_pct'] for b in bands];ax[2].plot(range(5),rates,'o-',color=color,label=method)
    ax[2].set(xticks=range(5),xticklabels=['1–2','3–5','6–15','16–30','31+'],ylim=(0,105),xlabel='Low-visibility run (frames)',ylabel='Same-ID return (%)',title='C  Fixed baseline cohort (233 events)')
    fig.suptitle('Lost-track recovery: fewer misses can create identity errors',fontsize=16,weight='bold');fig.savefig(OUT/'recovery_tradeoffs.png',dpi=180)
if __name__=='__main__':main()

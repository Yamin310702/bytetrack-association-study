"""Scene-by-scene review of the original five-floor experiment; no new tracker runs."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FIRST=ROOT/'threshold_sweep/results'
DIAG=ROOT/'failure_stage_diagnosis/results'
OUT=HERE/'results'
FLOORS=[.10,.12,.125,.13,.15]
VARIANTS=['fixed010','fixed012','fixed0125','fixed013','fixed015']
REASONS=['matched','no_cached_box_iou05_at_008','support_only_below_score_floor',
 'support_exported_but_clear_unmatched','support_exported_but_removed_in_preprocessing',
 'unused_high_box_birth_confirmation_wait','unused_low_has_active_edge_assignment_competition',
 'unused_low_prior_gt_track_lost_iou_eligible','unused_low_overlaps_unconfirmed_track',
 'unused_low_active_pool_but_no_iou_edge','unused_low_no_active_confirmed_track']

def read(path):return list(csv.DictReader(path.open()))
def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[FIRST/'metrics.csv',FIRST/'checks.json',DIAG/'scene_summary.csv',DIAG/'prior_track_status_by_reason.csv',
        DIAG/'score_band_outcomes.csv',DIAG/'transitions_vs_010.csv',DIAG/'checks.json',
        ROOT/'threshold_008_study/results/replay_checks.json']
    prior_checks=json.loads(inputs[-1].read_text())
    assert prior_checks['all_previous_five_exports_exact'] and len(prior_checks['previous_five_exports_exact'])==55
    plan=dict(scope='Read-only reanalysis of original .10/.12/.125/.13/.15 experiment, all 11 scenes. No recovery intervention and no .08 threshold result included.',
        geometry='All diagnostic support rebased to the original >=.10 detection cache. .08 diagnostics are auxiliary only; preservation of all .10+ detections and all 55 original exports was previously verified.',
        partition='A=no IoU>=.5 box in original .10 cache; B=some .10 box supports GT but none meets the tested higher floor; C=eligible support exists but CLEAR GT observation is missed. A+B+C equals actual FN.',
        identity='Original audited IDF1 values, not legacy values.',
        weak_outputs='Selected baseline .10-.15 output precision, not raw detection precision or calibrated score probability.',
        limitations='Inspected development data; geometric overlap and diagnostic labels do not uniquely identify physical causes. Scene-best floors are descriptive post-hoc choices.',
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    raw=read(FIRST/'metrics.csv');diags=read(DIAG/'scene_summary.csv')
    dlookup={(r['benchmark'],r['sequence'],r['variant']):r for r in diags}
    numeric=[]
    for r in raw:
        if r['sequence']=='COMBINED_SEQ':continue
        x={k:(v if k in ('benchmark','sequence','variant') else float(v)) for k,v in r.items()}
        for k in ('FP','FN','IDSW','Frag','IDTP','IDFP','IDFN','low_visibility_gt','low_visibility_matched'):x[k]=int(x[k])
        dg=dlookup[x['benchmark'],x['sequence'],x['variant']]
        for k in ('FP','FN','IDSW','Frag'):assert x[k]==int(dg[k])
        assert np.isclose(x['IDF1'],200*x['IDTP']/(2*x['IDTP']+x['IDFP']+x['IDFN']))
        numeric.append(x)
    assert len(numeric)==55
    scenes=sorted({(r['benchmark'],r['sequence']) for r in numeric})
    bands=read(DIAG/'score_band_outcomes.csv');transitions=read(DIAG/'transitions_vs_010.csv')
    prior=read(DIAG/'prior_track_status_by_reason.csv')
    summaries=[];deltas=[];parts=[];masked=[];comparisons=[];by_scene={}
    excluded={'no_cached_box_iou05_at_008','support_only_below_score_floor'}
    for benchmark,scene in scenes:
        group=sorted([r for r in numeric if r['benchmark']==benchmark and r['sequence']==scene],key=lambda r:r['threshold'])
        assert [r['threshold'] for r in group]==FLOORS
        base=group[0];dbase=dlookup[benchmark,scene,'fixed010']
        gt=int(dbase['evaluated_gt']);no10=int(dbase['no_cached_box_iou05_at_008'])+int(dbase['support_only_below_score_floor'])
        a008=int(dbase['no_cached_box_iou05_at_008'])
        baseline_gap=int(dbase['support_only_below_score_floor'])
        outcome={}
        bandrows=[r for r in bands if r['benchmark']==benchmark and r['sequence']==scene and r['variant']=='fixed010']
        selected_bands=['010_to_012','012_to_0125','0125_to_013','013_to_015']
        weak=Counter()
        for r in bandrows:
            if r['score_band'] in selected_bands:weak[r['outcome']]+=int(r['count'])
        weak_n=weak['TP']+weak['FP']
        weak_precision=100*weak['TP']/weak_n if weak_n else None
        hbest=max(r['HOTA'] for r in group);ibest=max(r['IDF1'] for r in group)
        best_h=[r['threshold'] for r in group if abs(r['HOTA']-hbest)<1e-10]
        best_i=[r['threshold'] for r in group if abs(r['IDF1']-ibest)<1e-10]
        cbase=base['FN']-no10
        secondary=sorted([(k,int(v)) for k,v in dbase.items() if k in REASONS[3:]],key=lambda kv:-kv[1])
        hprior={r['prior_track_status']:int(r['count']) for r in prior if r['benchmark']==benchmark and r['sequence']==scene and r['variant']=='fixed010' and r['reason']=='unused_low_active_pool_but_no_iou_edge'}
        assert sum(hprior.values())==int(dbase['unused_low_active_pool_but_no_iou_edge'])
        scene_masks={}
        for r in group:
            dg=dlookup[benchmark,scene,r['variant']]
            below=int(dg['support_only_below_score_floor'])-baseline_gap
            online=r['FN']-no10-below
            assert min(no10,below,online)>=0
            assert int(dg['no_cached_box_iou05_at_008'])==a008
            assert no10==gt-int(dbase['threshold_any_box_support'])
            assert below==int(dbase['threshold_any_box_support'])-int(dg['threshold_any_box_support'])
            assert online==sum(int(dg[k]) for k in REASONS[3:])
            parts.append(dict(benchmark=benchmark,sequence=scene,variant=r['variant'],threshold=r['threshold'],GT=gt,FN=r['FN'],
                A_no_support_in_original_010_cache=no10,A_pct_of_FN=100*no10/r['FN'],
                B_support_filtered_by_raised_floor=below,B_pct_of_FN=100*below/r['FN'],
                C_support_available_but_missed=online,C_pct_of_FN=100*online/r['FN']))
            ds=dict(benchmark=benchmark,sequence=scene,variant=r['variant'],threshold=r['threshold'],
                **{f'delta_{k}_vs_010':r[k]-base[k] for k in ('FP','FN','IDSW','Frag','IDF1','HOTA','low_visibility_matched')})
            deltas.append(ds)
            removed=set(selected_bands[:FLOORS.index(r['threshold'])])
            mask=Counter()
            for br in bandrows:
                if br['score_band'] in removed:mask[br['outcome']]+=int(br['count'])
            masked.append(dict(benchmark=benchmark,sequence=scene,variant=r['variant'],threshold=r['threshold'],
                baseline_selected_TP_below_floor=mask['TP'],baseline_selected_FP_below_floor=mask['FP'],baseline_selected_ignored_below_floor=mask['removed_in_preprocessing']))
            tr=Counter()
            if r['variant']!='fixed010':
                for t in transitions:
                    if t['benchmark']==benchmark and t['sequence']==scene and t['variant']==r['variant']:
                        tr[t['baseline_reason'],t['new_reason']]+=int(t['count'])
                gained=sum(v for (a,b),v in tr.items() if a!='matched' and b=='matched')
                lost=sum(v for (a,b),v in tr.items() if a=='matched' and b!='matched')
                assert lost-gained==r['FN']-base['FN']
                comparisons.append(dict(benchmark=benchmark,sequence=scene,variant=r['variant'],threshold=r['threshold'],
                    recovered_GT_observations=gained,newly_missed_GT_observations=lost,net_FN_change=lost-gained,
                    newly_missed_due_current_floor=tr['matched','support_only_below_score_floor'],
                    newly_missed_with_eligible_support=sum(v for (a,b),v in tr.items() if a=='matched' and b in REASONS[3:])))
            scene_masks[r['variant']]=dict(TP=mask['TP'],FP=mask['FP'])
        common=next(r for r in group if r['variant']=='fixed013')
        summary=dict(benchmark=benchmark,sequence=scene,GT=gt,baseline_FP=base['FP'],baseline_FN=base['FN'],baseline_IDSW=base['IDSW'],baseline_Frag=base['Frag'],
            baseline_IDF1=base['IDF1'],baseline_HOTA=base['HOTA'],baseline_tracking_recall_pct=100*(gt-base['FN'])/gt,
            baseline_optimistic_capacity_recall_pct=100*int(dbase['optimistic_one_to_one_capacity'])/gt,
            A_no_support_in_original_010_cache=no10,A_pct_of_baseline_FN=100*no10/base['FN'],
            C_support_available_but_missed=cbase,C_pct_of_baseline_FN=100*cbase/base['FN'],
            best_HOTA_floors=' / '.join(f'{v:g}' for v in best_h),best_HOTA=hbest,best_IDF1_floors=' / '.join(f'{v:g}' for v in best_i),best_IDF1=ibest,
            common_013_delta_HOTA=common['HOTA']-base['HOTA'],common_013_delta_IDF1=common['IDF1']-base['IDF1'],
            common_013_delta_FP=common['FP']-base['FP'],common_013_delta_FN=common['FN']-base['FN'],
            common_013_delta_IDSW=common['IDSW']-base['IDSW'],common_013_delta_Frag=common['Frag']-base['Frag'],
            selected_010_015_TP=weak['TP'],selected_010_015_FP=weak['FP'],selected_010_015_precision_pct=weak_precision,
            top_supported_FN_reason=secondary[0][0],top_supported_FN_count=secondary[0][1],
            no_iou_edge_prior_never_CLEAR_matched=hprior.get('never_CLEAR_matched_to_this_GT',0),
            no_iou_edge_prior_expired=hprior.get('prior_track_expired',0),
            no_iou_edge_prior_active_unmatched=hprior.get('prior_track_active_but_unmatched',0))
        summaries.append(summary)
        by_scene[scene]=dict(summary=summary,metrics=group,diagnostic_baseline=dbase,top_supported_reasons=secondary,
            prior_track_status_within_no_iou_edge=hprior,baseline_selected_masks=scene_masks)
    write('scene_overview.csv',summaries);write('all_five_scene_metrics.csv',numeric)
    write('scene_metric_deltas.csv',deltas);write('scene_FN_partition.csv',parts)
    write('baseline_selected_output_masks.csv',masked);write('scene_GT_transitions.csv',comparisons)
    (OUT/'scene_details.json').write_text(json.dumps(by_scene,ensure_ascii=False,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    matrix=np.array([[next(d['delta_HOTA_vs_010'] for d in deltas if d['sequence']==s['sequence'] and d['threshold']==f) for f in FLOORS] for s in summaries])
    limit=max(float(np.abs(matrix).max()),.01)
    fig,ax=plt.subplots(figsize=(8.3,7.8),layout='constrained')
    im=ax.imshow(matrix,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_yticks(range(11),[s['sequence'] for s in summaries]);ax.set_xticks(range(5),[f'{v:g}' for v in FLOORS])
    ax.set_xlabel('Minimum low-score confidence');ax.set_title('Per-scene HOTA change relative to 0.10\nOriginal five-floor experiment; higher is better')
    for i in range(11):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:+.3f}',ha='center',va='center',color='white' if abs(matrix[i,j])>limit*.58 else '#183743')
    fig.colorbar(im,ax=ax,label='HOTA difference (percentage points)',shrink=.8)
    fig.savefig(OUT/'scene_HOTA_changes.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,7.5),layout='constrained')
    y=np.arange(11);a=np.array([r['A_pct_of_baseline_FN'] for r in summaries]);b=100-a
    ax.barh(y,a,color='#b34e68',label='No IoU >=.5 box in original .10 cache')
    ax.barh(y,b,left=a,color='#16818c',label='Supporting .10+ box exists; GT still missed')
    for i,(v,w) in enumerate(zip(a,b)):
        if v>10:ax.text(v/2,i,f'{v:.1f}%',ha='center',va='center',color='white',fontweight='bold')
        if w>10:ax.text(v+w/2,i,f'{w:.1f}%',ha='center',va='center',color='white',fontweight='bold')
    ax.set_yticks(y,[r['sequence'] for r in summaries]);ax.invert_yaxis();ax.set_xlim(0,100)
    ax.set_xlabel('Share of actual FN at low-score floor 0.10 (%)');ax.set_title('Baseline missed observations: input support versus unused support\nGeometric partition, not unique physical-cause attribution')
    ax.legend(loc='outside lower center' if False else 'lower center',bbox_to_anchor=(.5,-.22),ncol=1,frameon=False)
    fig.savefig(OUT/'scene_baseline_FN_partition.png',dpi=180);plt.close(fig)
    checks=dict(scene_count=11,metric_rows=55,partition_rows=55,all_first_sweep_metrics_match_diagnostic_counts=True,
        all_FN_partitions_sum_exactly=True,all_transition_net_changes_match_FN=True,original_010_support_rebase_verified=True,
        previous_55_exports_were_exact=True,read_only_inputs_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in plan['inputs'].items()))
    assert checks['read_only_inputs_unchanged']
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    for r in summaries:print(r['sequence'],'best HOTA',r['best_HOTA_floors'],'delta .13',f"{r['common_013_delta_HOTA']:+.4f}",'no original box FN%',f"{r['A_pct_of_baseline_FN']:.1f}")

if __name__=='__main__':main()

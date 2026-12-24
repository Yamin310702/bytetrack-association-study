"""Final-paper tables from frozen same-detection accuracy/position/performance."""
from common_bounded import *
from official_adapter import PAIR_ORDER,method_name,vendor_fingerprint
import argparse,datetime
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def complete(path):
    p=json.loads((path/'STARTED.json').read_text());d=json.loads((path/'COMPLETE.json').read_text());assert_plan(path,p)
    assert not (path/'FAILURE.json').exists() and (path/'EVALUATION_COMPLETE.json').exists()
    assert d['predictions_locked_before_GT'] and vendor_fingerprint()==p['official_vendor']
    for f in d['files']:assert base.digest(path/f['path'])==f['sha256']
    return p,d

def main(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());ref=root/'reference';rp,rd=complete(ref)
    assert protocol['repeats']==4 and protocol['pair_order']==PAIR_ORDER and protocol['precision']=='FP32' and protocol['OSNet_max_batch']==64
    assert rp['device']==protocol['device'] and rp['scenes']==protocol['scenes'] and rp['seeds']==protocol['accuracy_seeds'] and rp['max_frames']==protocol['max_frames']
    expected=sum(min(protocol['max_frames'],i['frames']) if protocol['max_frames'] else i['frames'] for i in M['inputs'] if i['scene'] in protocol['scenes'])
    assert rd['identical_fresh_YOLO_frames']==expected and rd['Combined_frame_seed_checks']==expected*len(protocol['accuracy_seeds']) and rd['shared_detector_weights']
    for f in rd['detection_cache_files']:assert base.digest(ref/f['path'])==f['sha256']
    assert json.loads((ref/'detector_states.json').read_text())['identical']
    assert (ref/'position/DEFINITION.json').exists()
    metrics=pd.read_csv(ref/'tracking/full/metrics.csv');cols=[c for c in metrics if c not in ['sequence','variant']];seed=protocol['timing_seed']
    runs=[];execution=[];traces=[];samples=[];pairs=[];ref_inputs=json.loads((ref/'input_streams.json').read_text())
    for repeat in range(1,5):
        streams={}
        for arm in ['official','combined']:
            path=root/f'repeat_{repeat}'/arm;p,d=complete(path);method=method_name(arm,seed)
            assert p['arm']==arm and p['pair_index']==repeat and p['order_position']==PAIR_ORDER[repeat-1].index(arm)+1
            assert p['device']==protocol['device'] and p['scenes']==protocol['scenes'] and p['seeds']==[seed] and p['max_frames']==protocol['max_frames'] and p['warmup']==protocol['warmup']
            assert p['reference_complete_sha256']==base.digest(ref/'COMPLETE.json') and d['all_fresh_detections_exact_to_reference'] and d['all_outputs_exact_to_reference']
            for f in d['files']:assert base.digest(path/f['path'])==base.digest(ref/f['path'])
            execution.append(dict(repeat=repeat,arm=arm,position=p['order_position'],started_utc=p['started_utc'],finished_utc=d['finished_utc']))
            t=pd.read_csv(path/'timing_trace.csv');m=pd.read_csv(path/'memory_samples.csv');u=t[t.in_summary];assert len(t)==expected
            for scene in protocol['scenes']:
                q=t[t.scene==scene];assert q.frame.tolist()==list(range(1,len(q)+1)) and q.in_summary.tolist()==[i>protocol['warmup'] for i in q.frame]
            stream=json.loads((path/'input_streams.json').read_text());streams[arm]=stream
            for x,y in zip(stream,ref_inputs):
                assert x['scene']==y['scene'] and x['frames']==y['frames'] and x['detection_hash']==y['detection_hash']
                if arm=='combined':assert x['appearance_hash']==y['Combined_appearance_hash']
            pool=json.loads((path/'worker_pool.json').read_text());assert pool['workers']==(2 if arm=='combined' else 0)
            if arm=='combined':assert len(set(pool['worker_thread_ids']))==2 and pool['CUDA_cleanup'] and pool['max_frames_in_flight']==1
            for f in path.glob('device_*.json'):
                inventory=json.loads(f.read_text());assert all(x['all_frozen'] and x['devices']==['cuda:0' if protocol['device']=='cuda' else 'cpu'] for x in inventory)
                if arm=='official':assert len(inventory)==1 and inventory[0]['name']=='YOLO_detector_only'
            native=pd.read_csv(path/'tracking/full/metrics.csv').sort_values('sequence');rr=metrics[metrics.variant==method].sort_values('sequence')
            assert native.sequence.tolist()==rr.sequence.tolist() and np.array_equal(native[cols].values,rr[cols].values)
            record=dict(repeat=repeat,arm=arm,method=method,frames=len(t),timed_frames=len(u),pipeline_ms=u.pipeline_wall_ms.mean(),appearance_ms=u.OSNet_ms.mean(),tracking_update_ms=u.tracking_update_ms.mean(),YOLO_NMS_ms=u.YOLO_NMS_ms.mean(),p50_ms=u.pipeline_wall_ms.median(),p95_ms=u.pipeline_wall_ms.quantile(.95),FPS=1000/u.pipeline_wall_ms.mean())
            for k in ['retained_CPU_bytes','retained_CUDA_bytes','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes']:record[k]=int(m[k].max())
            record['process_lifetime_RSS_highwater_bytes']=d['process_lifetime_RSS_highwater_bytes_at_exit'];assert record['process_lifetime_RSS_highwater_bytes']>=m.process_lifetime_RSS_highwater_bytes.max()
            runs.append(record);t['repeat']=repeat;m['repeat']=repeat;traces.append(t);samples.append(m)
        assert [{k:v for k,v in r.items() if k!='appearance_hash'} for r in streams['official']]==[{k:v for k,v in r.items() if k!='appearance_hash'} for r in streams['combined']]
        pairs.append(dict(repeat=repeat,identical_YOLO=True,each_method_reproduces_reference=True,native_accuracy_stable=True))
    dst=root/'summary';dst.mkdir(exist_ok=True);runs=pd.DataFrame(runs);ex=pd.DataFrame(execution).sort_values(['repeat','position'])
    records=list(ex.itertuples())
    for a,b in zip(records,records[1:]):assert datetime.datetime.fromisoformat(a.finished_utc)<=datetime.datetime.fromisoformat(b.started_utc)
    ex.to_csv(dst/'execution_order.csv',index=False);runs.to_csv(dst/'run_comparison.csv',index=False);metrics.to_csv(dst/'accuracy_all_seeds.csv',index=False)
    primary=metrics[(metrics.sequence=='COMBINED_SEQ')&metrics.variant.isin(['Official_ByteTrack',method_name('combined',seed)])];primary.to_csv(dst/'accuracy_primary.csv',index=False)
    own=metrics[(metrics.sequence=='COMBINED_SEQ')&metrics.variant.str.startswith('Combined_s')]
    own[['IDF1','HOTA','IDSW','FN','FP','Frag']].agg(['mean','std','min','max']).to_csv(dst/'Combined_seed_statistics.csv')
    tr=pd.concat(traces);mem=pd.concat(samples)
    tr[tr.in_summary].groupby(['repeat','arm','scene'])[['pipeline_wall_ms','OSNet_ms','tracking_update_ms','YOLO_NMS_ms']].mean().reset_index().to_csv(dst/'scene_runtime.csv',index=False);mem.to_csv(dst/'memory_samples.csv',index=False)
    cost=['pipeline_ms','appearance_ms','tracking_update_ms','RSS_sample_bytes','process_lifetime_RSS_highwater_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes'];delta=[]
    for repeat in range(1,5):
        a=runs[(runs.repeat==repeat)&(runs.arm=='official')].iloc[0];b=runs[(runs.repeat==repeat)&(runs.arm=='combined')].iloc[0];r=dict(repeat=repeat)
        for c in cost:r[c+'_Combined_minus_Official']=b[c]-a[c];r[c+'_ratio']=b[c]/a[c] if a[c] else None
        delta.append(r)
    delta=pd.DataFrame(delta);delta.to_csv(dst/'paired_cost_differences.csv',index=False)
    consistency=[]
    for c in cost:
        x=delta[c+'_Combined_minus_Official'];ratio=delta[c+'_ratio']
        consistency.append(dict(measure=c,mean_difference=x.mean(),median_difference=x.median(),min_difference=x.min(),max_difference=x.max(),Combined_lower_pairs=int((x<0).sum()),Combined_higher_pairs=int((x>0).sum()),equal_pairs=int((x==0).sum()),mean_Combined_over_Official_ratio=ratio.mean()))
    pd.DataFrame(consistency).to_csv(dst/'repeat_consistency.csv',index=False)
    for name in ['position_summary.csv','position_paired.csv','position_paired_rows.csv','prior_exclusions.csv','prior_gap_mode.csv','prior_paired_gap_mode.csv','DEFINITION.json']:
        p=ref/'position'/name
        if p.exists():(dst/name).write_bytes(p.read_bytes())
    pp=pd.read_csv(dst/'position_paired.csv');pos=pp[(pp.comparison==method_name('combined',seed))&(pp.scene=='COMBINED_SEQ')];pos.to_csv(dst/'position_primary.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False});colors=['#8064ac','#198e91'];means=runs.groupby('arm')[cost].mean().loc[['official','combined']]
    fig,axs=plt.subplots(2,3,figsize=(15,8))
    for ax,c,title,scale in zip(axs.flat,cost[:2]+['tracking_update_ms','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes'],['Full pipeline (ms/frame)','Required appearance extraction (ms/frame)','Tracking update only (ms/frame)','Sampled RSS, mean run max (MiB)','CUDA peak allocated (MiB)','CUDA peak reserved (MiB)'],[1,1,1,2**20,2**20,2**20]):
        v=means[c]/scale;ax.bar(['Official','Combined'],v,color=colors);ax.set_title(title)
        for i,x in enumerate(v):ax.text(i,x,f'{x:.3f}',ha='center',va='bottom')
    fig.suptitle('Same YOLO detections; method-specific required costs');fig.tight_layout();fig.savefig(dst/'runtime_memory.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(14,4));pt=primary.set_index('variant').loc[['Official_ByteTrack',method_name('combined',seed)]]
    for ax,c in zip(axs,['IDF1','HOTA','IDSW','FN']):
        ax.bar(['Official','Combined'],pt[c],color=colors);ax.set_title(c+(' ↑' if c in ['IDF1','HOTA'] else ' ↓'))
    fig.tight_layout();fig.savefig(dst/'accuracy.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,kind in zip(axs,['output_common_target','prior_common_target','prior_common_same_source']):
        q=pos[pos.kind==kind].set_index('method').reindex(['Official_ByteTrack',method_name('combined',seed)])
        ax.bar(['Official','Combined'],q.mean_l2_diag_pct,color=colors);ax.set_title(kind.replace('_',' ')+'\nn='+str(int(q.n.iloc[0])));ax.set_ylabel('Mean center error (% image diagonal)')
    fig.tight_layout();fig.savefig(dst/'position_error.png',dpi=170);plt.close(fig)
    rows=pd.read_csv(ref/'position/position_paired_rows.csv');q=rows[(rows.comparison==method_name('combined',seed))&(rows.kind=='output_common_target')]
    if not q.empty:
        chosen=q.groupby(['scene','gt_id']).size().sort_values(ascending=False);scene,g=chosen.index[0];example=q[(q.scene==scene)&(q.gt_id==g)].sort_values('frame')
        fig,ax=plt.subplots(figsize=(7,5));ax.plot(example.gt_x,example.gt_y,label='GT',color='#3e424b');ax.plot(example.official_x,example.official_y,label='Official output',alpha=.7,color=colors[0]);ax.plot(example.combined_x,example.combined_y,label='Combined output',alpha=.7,color=colors[1]);ax.invert_yaxis();ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('x (pixels)');ax.set_ylabel('y (pixels)');ax.set_title(f'{scene}, GT {g}: largest common-output sample count');ax.legend();fig.tight_layout();fig.savefig(dst/'trajectory_example.png',dpi=170);plt.close(fig)
    report='# Final controlled comparison: official ByteTrack tracker vs Combined V138\n\n'
    report+=f"Same T4, same frozen YOLO detector weights and exact per-frame xyxy/confidence/order. Official source commit: {M['official']}; declared config: {rp['official_config']}. Accuracy covers seeds {protocol['accuracy_seeds']}; four balanced paired performance repeats use predeclared seed {seed}.\n\n"
    report+='Official GPU cost contains only the shared YOLO detector; no unused V138 motion/ranker/OSNet parameters or P3 capture hook are charged. Combined includes every required feature/motion/association module. Input cache is a correctness reference, not a free detector: each performance pass computes fresh YOLO/NMS and must match it exactly outside timers. Both process-RSS values include the same small CPU canonical cache/shared harness imports. Detector input hashes and each method output reproduce the locked reference in all eight passes.\n\n'
    for arm in ['official','combined']:
        a=runs[runs.arm==arm]
        report+=f"- {arm}: mean pipeline {a.pipeline_ms.mean():.3f} ms/frame; appearance {a.appearance_ms.mean():.3f}; tracking-update-only {a.tracking_update_ms.mean():.3f}; sampled RSS mean maxima {a.RSS_sample_bytes.mean()/2**20:.2f} MiB; CUDA allocated/reserved mean scene/run peaks {a.CUDA_peak_allocated_bytes.mean()/2**20:.2f}/{a.CUDA_peak_reserved_bytes.mean()/2**20:.2f} MiB.\n"
    report+='''\nRead accuracy_primary.csv and accuracy_all_seeds.csv for ALL tradeoffs,including FP/IDSW/Frag. The two methods are NOT required to have equal tracking outputs/accuracy; only detections are shared, and each method must exactly reproduce its own frozen reference. Native whole-sequence metrics are evaluated after forward locks,never chunk-averaged.\n\nPosition: position_primary.csv separates output localization on common native-CLEAR matched GT/frame targets, pre-association priors on common targets, and strict common targets with the same source observation frame. Report n plus all-match/prior coverage and exclusions; errors alone can hide missing difficult people. Mean L2 and RMSE are center errors; %image diagonal handles different resolutions. Zero samples yield missing values,not zero error. Priors use source-frame accepted GT matches offline,not current target matching; duplicate selection uses shortest source gap then raw ID,never target distance. Observation gaps are not proven occlusion durations. Combined visual motion uses current-frame P3 features and is NOT blind forecasting. These are system-level estimates,not an isolated neural-head-versus-identical-KF-state ablation. Motion diagnostics exist only in the reference phase; performance has no tracing or shadow copies.\n\nResource scopes: full pipeline includes image prep/transfers/YOLO and all method-required appearance/motion/tracking. Tracking-update-only excludes appearance extraction and cannot be called total tracking cost. Pool/model/operator startup/warmup,shutdown,exports,hashes/equality checks,logs,memory inspection and GT evaluation are outside frame timers. First10 frames per scene remain in outputs/GPU peaks and are excluded only from latency summaries. Retained non-model state includes original official removed tracks and Combined maps/aliases but excludes weights/cache/logs. RSS sampling can miss peaks;OS lifetime ru_maxrss includes loading/warmup/worker buffers/exports. CUDA allocated/reserved is not total device/context VRAM. Four repeats and balanced order are descriptive,not a statistical significance guarantee. Report scene regressions and p95 as well as means.\n\nThese are already-used MOT17 development scenes04/05/11,not independent validation or the paper's published MOT17-test/V100 benchmark. This is the pinned official tracker adapted to shared YOLO detections,not reproduction of the paper's original detector/training pipeline. No training/tuning or DanceTrack0016/0020 access. Do not claim overall superiority if IDSW/FP/Frag,time,memory or position errors are worse; show the measured tradeoff.\n'''
    (dst/'REPORT.md').write_text(report);base.save(dst/'CHECKS.json',dict(exact_same_YOLO_detections=True,each_method_exactly_reproduces_own_reference=True,native_accuracy_stable=True,position_definitions_and_coverage_exported=True,balanced_execution_verified=True,pairs=pairs,protocol=protocol))
    print(report,flush=True);print('FINAL PAPER TABLES READY:',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)

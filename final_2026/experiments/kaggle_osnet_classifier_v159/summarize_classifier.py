"""Audit paired classifier-only optimization and report measured benefits or regressions."""
from common_bounded import *
from classifier_variant import PAIR_ORDER,method_name
import argparse,datetime
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def complete(path):
    p=json.loads((path/'STARTED.json').read_text());d=json.loads((path/'COMPLETE.json').read_text());assert_plan(path,p)
    assert not (path/'FAILURE.json').exists() and (path/'EVALUATION_COMPLETE.json').exists() and d['predictions_locked_before_GT']
    for row in d['files']:assert base.digest(path/row['path'])==row['sha256']
    return p,d

def hardware(root,protocol):
    if protocol['device']=='cpu':return dict(local_CPU_validation_only=True,actual_T4=False)
    paths=[root/'proof']+[root/f'repeat_{i}'/a for i in range(1,5) for a in PAIR_ORDER[i-1]];records=[]
    for path in paths:
        row=json.loads((path/'single_T4_guard.json').read_text())
        assert row['visible_CUDA_device_count']==1 and row['CUDA_VISIBLE_DEVICES']=='0' and row['selected_logical_device']=='cuda:0' and 'T4' in row['GPU_name']
        assert row['UUID_match_verified'] and row['normalized_GPU_UUID']==protocol['normalized_GPU_UUID'] and row['physical_GPU_UUID']==protocol['physical_GPU_UUID'] and row['physical_GPU_index']==protocol['physical_GPU_index']
        records.append(dict(run=str(path.relative_to(root)),**row))
    return dict(same_single_T4_all_9_processes=True,actual_T4=True,runs=records)

def main(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());proof=root/'proof';pp,pd0=complete(proof)
    assert protocol['repeats']==4 and protocol['pair_order']==PAIR_ORDER and protocol['precision']=='FP32' and protocol['OSNet_max_batch']==64
    assert protocol['only_change']=='Remove unused OSNet eval classifier after strict CPU load, before GPU transfer'
    assert pp['device']==protocol['device'] and pp['scenes']==protocol['scenes'] and pp['seeds']==protocol['accuracy_seeds'] and pp['max_frames']==protocol['max_frames']
    N=sum(min(protocol['max_frames'],i['frames']) if protocol['max_frames'] else i['frames'] for i in M['inputs'] if i['scene'] in protocol['scenes'])
    assert pd0['exact_embedding_frame_checks']==N and pd0['exact_tracking_frame_seed_checks']==N*len(protocol['accuracy_seeds']) and pd0['unused_classifier_calls']==0 and pd0['OSNet_max_batch_observed']<=64
    for row in pd0['detection_cache_files']:assert base.digest(proof/row['path'])==row['sha256']
    info=json.loads((proof/'classifier_change.json').read_text());assert info['combined']['active_state_SHA256']==info['no_classifier']['active_state_SHA256']
    assert info['combined']['classifier_parameter_bytes']==8415252 and info['no_classifier']['classifier_parameter_bytes']==0
    hw=hardware(root,protocol);metrics=pd.read_csv(proof/'tracking/full/metrics.csv');metric_cols=[c for c in metrics if c not in ['sequence','variant']]
    for seed in protocol['accuracy_seeds']:
        left=metrics[metrics.variant==method_name('combined',seed)].sort_values('sequence');right=metrics[metrics.variant==method_name('no_classifier',seed)].sort_values('sequence')
        assert left.sequence.tolist()==right.sequence.tolist() and np.array_equal(left[metric_cols].values,right[metric_cols].values)
        for scene in protocol['scenes']:
            a=proof/'tracking/full/MOT17/trackers'/method_name('combined',seed)/'data'/f'{scene}.txt';b=proof/'tracking/full/MOT17/trackers'/method_name('no_classifier',seed)/'data'/f'{scene}.txt';assert base.digest(a)==base.digest(b)
    proof_stream=json.loads((proof/'input_streams.json').read_text());runs=[];execution=[];scene_cost=[];memory=[];traces=[]
    for repeat in range(1,5):
        for arm in PAIR_ORDER[repeat-1]:
            path=root/f'repeat_{repeat}'/arm;p,d=complete(path);method=method_name(arm,protocol['timing_seed'])
            assert p['arm']==arm and p['pair_index']==repeat and p['order_position']==PAIR_ORDER[repeat-1].index(arm)+1 and p['seeds']==[protocol['timing_seed']]
            assert p['device']==protocol['device'] and p['scenes']==protocol['scenes'] and p['max_frames']==protocol['max_frames'] and p['warmup']==protocol['warmup']
            assert d['all_fresh_detections_and_appearance_exact'] and d['all_outputs_exact_to_proof'] and d['proof_complete_SHA256']==base.digest(proof/'COMPLETE.json')
            assert json.loads((path/'classifier_change.json').read_text())==info[arm]
            pool=json.loads((path/'worker_pool.json').read_text());assert pool['workers']==2 and pool['CUDA_cleanup'] and len(set(pool['worker_thread_ids']))==2
            actual=json.loads((path/'input_streams.json').read_text())
            assert actual==[{k:v for k,v in r.items() if k!='batch_raw_embedding_hash'} for r in proof_stream]
            for row in d['files']:assert row['sha256']==base.digest(proof/row['path'])
            native=pd.read_csv(path/'tracking/full/metrics.csv').sort_values('sequence');reference=metrics[metrics.variant==method].sort_values('sequence')
            assert native.sequence.tolist()==reference.sequence.tolist() and np.array_equal(native[metric_cols].values,reference[metric_cols].values)
            t=pd.read_csv(path/'timing_trace.csv');m=pd.read_csv(path/'memory_samples.csv');assert len(t)==N
            for scene in protocol['scenes']:
                q=t[t.scene==scene];assert q.frame.tolist()==list(range(1,len(q)+1)) and q.in_summary.tolist()==[f>protocol['warmup'] for f in q.frame]
                inventory=json.loads((path/f'device_{scene}.json').read_text());assert all(r['devices']==['cuda:0' if protocol['device']=='cuda' else 'cpu'] and r['all_frozen'] for r in inventory)
            u=t[t.in_summary];row=dict(repeat=repeat,arm=arm,method=method,frames=len(t),timed_frames=len(u),pipeline_ms=u.pipeline_wall_ms.mean(),appearance_ms=u.OSNet_ms.mean(),tracking_update_ms=u.tracking_update_ms.mean(),YOLO_NMS_ms=u.YOLO_NMS_ms.mean(),p50_ms=u.pipeline_wall_ms.median(),p95_ms=u.pipeline_wall_ms.quantile(.95))
            row['FPS']=1000/row['pipeline_ms']
            for c in ['RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes','retained_CPU_bytes','retained_CUDA_bytes']:row[c]=int(m[c].max())
            row['process_lifetime_RSS_highwater_bytes']=d['process_lifetime_RSS_highwater_bytes_at_exit'];runs.append(row)
            execution.append(dict(repeat=repeat,position=p['order_position'],arm=arm,started_utc=p['started_utc'],finished_utc=d['finished_utc']))
            for scene,q in u.groupby('scene'):scene_cost.append(dict(repeat=repeat,arm=arm,scene=scene,pipeline_ms=q.pipeline_wall_ms.mean(),appearance_ms=q.OSNet_ms.mean(),tracking_update_ms=q.tracking_update_ms.mean()))
            m['repeat']=repeat;t['repeat']=repeat;memory.append(m);traces.append(t)
    dst=root/'summary';dst.mkdir(exist_ok=True);runs=pd.DataFrame(runs);execution=pd.DataFrame(execution).sort_values(['repeat','position']);ee=list(execution.itertuples())
    for a,b in zip(ee[:-1],ee[1:]):assert datetime.datetime.fromisoformat(a.finished_utc)<=datetime.datetime.fromisoformat(b.started_utc)
    runs.to_csv(dst/'run_comparison.csv',index=False);execution.to_csv(dst/'execution_order.csv',index=False);metrics.to_csv(dst/'accuracy_all_seeds.csv',index=False)
    metrics[(metrics.sequence=='COMBINED_SEQ')&metrics.variant.isin([method_name(a,protocol['timing_seed']) for a in ['combined','no_classifier']])].to_csv(dst/'accuracy_primary.csv',index=False)
    pd.DataFrame(scene_cost).to_csv(dst/'scene_runtime.csv',index=False);pd.concat(memory).to_csv(dst/'memory_samples.csv',index=False);pd.concat(traces).to_csv(dst/'timing_trace.csv',index=False)
    columns=['pipeline_ms','appearance_ms','tracking_update_ms','p95_ms','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes'];differences=[]
    for repeat in range(1,5):
        a=runs[(runs.repeat==repeat)&(runs.arm=='combined')].iloc[0];b=runs[(runs.repeat==repeat)&(runs.arm=='no_classifier')].iloc[0];row=dict(repeat=repeat)
        for c in columns:row[c+'_delta']=b[c]-a[c];row[c+'_change_pct']=100*(b[c]-a[c])/a[c] if a[c] else None
        differences.append(row)
    delta=pd.DataFrame(differences);delta.to_csv(dst/'paired_differences.csv',index=False);consistency=[]
    for c in columns:
        x=delta[c+'_delta'];consistency.append(dict(measure=c,mean_delta=x.mean(),min_delta=x.min(),max_delta=x.max(),lower_pairs=int((x<0).sum()),higher_pairs=int((x>0).sum()),equal_pairs=int((x==0).sum())))
    pd.DataFrame(consistency).to_csv(dst/'repeat_consistency.csv',index=False)
    means=runs.groupby('arm').mean(numeric_only=True).loc[['combined','no_classifier']]
    (dst/'classifier_change.json').write_text(json.dumps(info,indent=2));(dst/'KAGGLE_HARDWARE_CHECKS.json').write_text(json.dumps(hw,indent=2))
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False});fig,axs=plt.subplots(2,3,figsize=(14,8));colors=['#7856a5','#138a8d']
    for ax,c,title,scale in zip(axs.flat,['pipeline_ms','appearance_ms','tracking_update_ms','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes','RSS_sample_bytes'],['Full pipeline (ms/frame)','Appearance (ms/frame)','Tracking update (ms/frame)','Peak allocated VRAM (MiB)','Peak reserved VRAM (MiB)','Sampled max RAM (MiB)'],[1,1,1,2**20,2**20,2**20]):
        vals=means[c]/scale;ax.bar(['Combined','No classifier'],vals,color=colors);ax.set_title(title)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.3f}',ha='center',va='bottom')
    fig.suptitle('Unused OSNet classifier removal; exact outputs required');fig.tight_layout();fig.savefig(dst/'runtime_memory.png',dpi=170);plt.close(fig)
    platform='Kaggle one T4' if protocol['device']=='cuda' else 'LOCAL CPU QA ONLY; not a T4 result'
    report=f'# OSNet unused-classifier experiment — {platform}\n\nExact raw/normalized appearance embeddings,original batch shapes/order and tracking outputs/KF+alias state passed for {N} frames × {len(protocol["accuracy_seeds"])} seeds. Frozen checkpoint active weights match; classifier was never called. Native FN/FP/IDSW/Frag/IDF1/HOTA are identical between variants and every repeat reproduces its own locked proof. No training/tuning/new tracker rules.\n\n'
    for arm in ['combined','no_classifier']:
        r=means.loc[arm];report+=f'- {arm}: mean full pipeline {r.pipeline_ms:.3f}ms/frame; effective FPS {1000/r.pipeline_ms:.3f}; appearance {r.appearance_ms:.3f}ms; mean per-run peak allocated/reserved {r.CUDA_peak_allocated_bytes/2**20:.3f}/{r.CUDA_peak_reserved_bytes/2**20:.3f}MiB; sampled max RSS {r.RSS_sample_bytes/2**20:.2f}MiB.\n'
    a,b=means.loc['combined'],means.loc['no_classifier'];runtime=100*(b.pipeline_ms-a.pipeline_ms)/a.pipeline_ms
    report+=f'\nNo-classifier runtime change: {runtime:+.3f}%. Peak allocated change: {(b.CUDA_peak_allocated_bytes-a.CUDA_peak_allocated_bytes)/2**20:+.3f}MiB. Peak reserved change: {(b.CUDA_peak_reserved_bytes-a.CUDA_peak_reserved_bytes)/2**20:+.3f}MiB. The unused parameter storage removed is8.025410MiB; measured peaks/reservation can differ because allocator and workspace behavior matters. The classifier already performed no inference computation,so do not expect a large speedup or claim one if repeats do not support it.\n\n'
    report+='Four balanced paired repeats,AB/BA/BA/AB,primary seed20261203; all3 seeds in accuracy proof. Both recompute fresh YOLO/NMS and required OSNet/motion/tracking in separate processes. Identical FP32,batch64/tails,CPU functions,two workers,cleanup,track rules and synchronized timing. Hashes,exports,logging,memory inspection and native GT evaluation are outside frame timers. First10 frames per scene excluded only from latency summaries. Full-pipeline queue/wait/collection costs included. No extra embedding hooks or duplicated models in performance passes.\n\nMemory is per-process CUDA peak allocated/reserved after method-specific warmup,not total GPU/context VRAM. Sampled RSS can miss peaks; OS lifetime highwater includes loading/warmup/cache/export. Retained state excludes weights/cache/logs; same small canonical detection cache is included in both process RAM. Classifier is removed on CPU before device transfer,not temporarily allocated on GPU and not offloaded to CPU.\n\nReport all repeats,scenes,p95 and RAM/VRAM tradeoffs; four pairs are descriptive,not proof of significance. Results are Kaggle-session engineering measurements on development scenes04/05/11,not an independent test or an accuracy improvement. Do not pool with previous Colab/Kaggle sessions. Exact unchanged outputs imply unchanged position results for the same evaluator,but this notebook does not re-run the earlier position diagnostics.\n'
    (dst/'REPORT.md').write_text(report)
    base.save(dst/'CHECKS.json',dict(exact_raw_and_normalized_embeddings=True,exact_batch_inputs_and_order=True,exact_tracking_outputs_and_checked_states=True,active_weights_unchanged=True,unused_classifier_calls=0,all_seed_native_accuracy_unchanged=True,all_8_passes_reproduce_proof=True,four_balanced_pairs_verified=True,same_hardware_checks=hw,protocol=protocol))
    print(report,flush=True);print('CLASSIFIER SUMMARY READY:',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)

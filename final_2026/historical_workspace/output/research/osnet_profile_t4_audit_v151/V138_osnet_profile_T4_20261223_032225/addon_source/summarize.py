"""Validate outputs and profile accounting before displaying diagnostic timings."""
from common_bounded import *
from osnet_profile import CPU_STAGES,GPU_STAGES
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def completed(path):
    p=json.loads((path/'STARTED.json').read_text());d=json.loads((path/'COMPLETE.json').read_text())
    assert not (path/'FAILURE.json').exists();assert_plan(path,p)
    assert (path/'EVALUATION_COMPLETE.json').exists()
    for r in d['files']:assert base.digest(path/r['path'])==r['sha256']
    return p,d

def close(a,b):return np.allclose(a,b,rtol=0,atol=1e-8,equal_nan=True)

def main(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());proof=root/'proof';pp,pd_=completed(proof)
    assert protocol['precision']=='FP32' and protocol['OSNet_max_batch']==64 and protocol['arms']==['bounded','profiled']
    assert pd_['equivalence_passed'] and pd_['all_model_inputs_exact'] and pd_['all_outputs_exact'] and pd_['independent_fresh_detections_P3_OSNet_exact']
    assert pp['device']==protocol['device'] and pp['mode']=='fresh' and pp['scenes']==protocol['scenes'] and pp['max_frames']==protocol['max_frames'] and pp['seeds']==protocol['proof_seeds']
    metrics=pd.read_csv(proof/'tracking/full/metrics.csv');cols=[c for c in metrics if c not in ['sequence','variant']]
    for seed in protocol['proof_seeds']:
        a=metrics[metrics.variant==f'bounded_s{seed}'].sort_values('sequence');b=metrics[metrics.variant==f'profiled_s{seed}'].sort_values('sequence')
        assert a.sequence.tolist()==b.sequence.tolist() and np.array_equal(a[cols].values,b[cols].values)
    run_rows=[];frames=[];batches=[];pairs=[]
    for repeat in range(1,protocol['repeats']+1):
        for seed in protocol['timing_seeds']:
            streams={};outputs={}
            for arm in protocol['arms']:
                path=root/f'repeat_{repeat}'/f'{arm}_s{seed}';p,d=completed(path)
                assert p['device']==protocol['device'] and p['arm']==arm and p['seeds']==[seed] and p['scenes']==protocol['scenes'] and p['max_frames']==protocol['max_frames'] and p['warmup']==protocol['warmup']
                assert d['all_outputs_exact_to_proof'] and d['equivalence_proof_sha256']==base.digest(proof/'COMPLETE.json')
                t=pd.read_csv(path/'timing_trace.csv');m=pd.read_csv(path/'memory_samples.csv');used=t[t.in_summary]
                expected=sum(min(protocol['max_frames'],i['frames']) if protocol['max_frames'] else i['frames'] for i in M['inputs'] if i['scene'] in protocol['scenes'])
                assert len(t)==expected and len(t[['scene','frame']].drop_duplicates())==expected
                for scene in protocol['scenes']:
                    q=t[t.scene==scene];assert q.frame.tolist()==list(range(1,len(q)+1))
                assert m.max_track_records.max()<=2 and m.max_stream_records.max()<=2 and m.max_context_records.max()<=12
                assert (m.detector_capture_tensors==3).all(),'CUDA cleanup is outside this experiment.'
                for f in d['files']:assert base.digest(path/f['path'])==base.digest(proof/f['path'])
                outputs[arm]=d['files'];streams[arm]=[{k:v for k,v in row.items() if k!='method'} for row in json.loads((path/'input_streams.json').read_text())]
                native=pd.read_csv(path/'tracking/full/metrics.csv').sort_values('sequence');ref=metrics[metrics.variant==f'{arm}_s{seed}'].sort_values('sequence')
                assert native.sequence.tolist()==ref.sequence.tolist() and np.array_equal(native[cols].values,ref[cols].values)
                rec=dict(repeat=repeat,seed=seed,arm=arm,frames=len(t),timed_frames=len(used),pipeline_ms=used.pipeline_wall_ms.mean(),OSNet_wall_ms=used.OSNet_ms.mean(),tracking_ms=used.tracking_only_ms.mean(),pipeline_p50_ms=used.pipeline_wall_ms.median(),pipeline_p95_ms=used.pipeline_wall_ms.quantile(.95),CUDA_peak_allocated_MiB=m.CUDA_peak_allocated_bytes.max()/2**20,CUDA_peak_reserved_MiB=m.CUDA_peak_reserved_bytes.max()/2**20,event_readout_cpu_wall_ms=0.)
                if arm=='profiled':
                    f=pd.read_csv(path/'OSNet_frame_profile.csv');b=pd.read_csv(path/'OSNet_batch_profile.csv');assert len(f)==len(t)
                    assert f[['scene','frame','in_summary']].equals(t[['scene','frame','in_summary']]) and close(f.OSNet_wall_ms,t.OSNet_ms)
                    assert ((f.valid_crops+f.invalid_crops)==f.boxes).all() and (f.batches==np.ceil(f.valid_crops/64)).all()
                    assert close(f.CPU_preprocess_wall_ms,f[[s+'_cpu_wall_ms' for s in CPU_STAGES if s!='scatter']].sum(axis=1))
                    assert (f[[s+'_cpu_wall_ms' for s in CPU_STAGES]]>=0).all().all() and (f.event_readout_cpu_wall_ms>=0).all()
                    assert len(b)==int(f.batches.sum())
                    for row in f.itertuples():
                        bb=b[(b.scene==row.scene)&(b.frame==row.frame)]
                        sizes=[min(64,row.valid_crops-start) for start in range(0,row.valid_crops,64)]
                        assert bb.batch_size.tolist()==sizes and bb.batch_index.tolist()==list(range(len(sizes)))
                        for stage in GPU_STAGES:
                            assert close(bb[stage+'_host_api_ms'].sum(),getattr(row,stage+'_host_api_ms'))
                            if protocol['device']=='cuda':assert close(bb[stage+'_cuda_event_ms'].sum(),getattr(row,stage+'_cuda_event_ms'))
                    gpu_cols=[s+'_cuda_event_ms' for s in GPU_STAGES]
                    if protocol['device']=='cuda':assert np.isfinite(f[gpu_cols]).all().all() and (f[gpu_cols]>=0).all().all() and np.isfinite(b[gpu_cols]).all().all()
                    else:assert f[gpu_cols].isna().all().all()
                    f['repeat']=repeat;b['repeat']=repeat;frames.append(f);batches.append(b)
                    rec['event_readout_cpu_wall_ms']=f[f.in_summary].event_readout_cpu_wall_ms.mean()
                run_rows.append(rec)
            assert streams['bounded']==streams['profiled']
            for x,y in zip(outputs['bounded'],outputs['profiled']):assert Path(x['path']).name==Path(y['path']).name and x['sha256']==y['sha256']
            pairs.append(dict(repeat=repeat,seed=seed,predictions_exact=True,neural_input_streams_exact=True,native_metrics_exact=True,profile_accounting_valid=True))
    dst=root/'summary';dst.mkdir(exist_ok=True);runs=pd.DataFrame(run_rows);f=pd.concat(frames,ignore_index=True);b=pd.concat(batches,ignore_index=True);used=f[f.in_summary];bu=b[b.in_summary]
    runs.to_csv(dst/'run_comparison.csv',index=False);metrics.to_csv(dst/'accuracy_all_seeds.csv',index=False);f.to_csv(dst/'OSNet_frame_profile.csv',index=False);b.to_csv(dst/'OSNet_batch_profile.csv',index=False)
    delta=[]
    for key,a in runs[runs.arm=='bounded'].set_index(['repeat','seed']).iterrows():
        z=runs[(runs.repeat==key[0])&(runs.seed==key[1])&(runs.arm=='profiled')].iloc[0];rec=dict(repeat=key[0],seed=key[1])
        for col in ['pipeline_ms','OSNet_wall_ms','tracking_ms']:
            rec[col+'_profile_delta']=z[col]-a[col];rec[col+'_profile_delta_pct']=100*(z[col]-a[col])/a[col]
        rec['event_readout_cpu_wall_ms_outside_pipeline']=z.event_readout_cpu_wall_ms;delta.append(rec)
    delta=pd.DataFrame(delta);delta.to_csv(dst/'profiling_overhead.csv',index=False)
    cpu=[];gpu=[];host=[]
    for s in CPU_STAGES:
        x=used[s+'_cpu_wall_ms'];cpu.append(dict(stage=s,mean_ms_per_frame=x.mean(),p50_ms_per_frame=x.median(),p95_ms_per_frame=x.quantile(.95)))
    for s in GPU_STAGES:
        x=used[s+'_cuda_event_ms'];gpu.append(dict(stage=s,mean_ms_per_frame=x.mean(),p50_ms_per_frame=x.median(),p95_ms_per_frame=x.quantile(.95)))
        x=used[s+'_host_api_ms'];host.append(dict(stage=s,mean_ms_per_frame=x.mean(),p50_ms_per_frame=x.median(),p95_ms_per_frame=x.quantile(.95)))
    cpu=pd.DataFrame(cpu);gpu=pd.DataFrame(gpu);host=pd.DataFrame(host)
    cpu.to_csv(dst/'CPU_wall_breakdown.csv',index=False);gpu.to_csv(dst/'CUDA_event_breakdown.csv',index=False);host.to_csv(dst/'Host_API_wall_breakdown.csv',index=False)
    group_cols=['repeat','scene'];stage_cols=['OSNet_wall_ms','CPU_preprocess_wall_ms']+[s+'_cpu_wall_ms' for s in CPU_STAGES]+[s+'_cuda_event_ms' for s in GPU_STAGES]+['valid_crops','batches']
    used.groupby(group_cols)[stage_cols].mean().reset_index().to_csv(dst/'scene_breakdown.csv',index=False)
    bu.groupby('batch_size')[[s+'_cuda_event_ms' for s in GPU_STAGES]+[s+'_host_api_ms' for s in GPU_STAGES]].agg(['count','mean','median']).to_csv(dst/'batch_size_breakdown.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(13,4))
    axs[0].barh(cpu.stage,cpu.mean_ms_per_frame,color='#198e91');axs[0].set_title('CPU stages: measured wall time');axs[0].set_xlabel('ms/frame (instrumented run)')
    if protocol['device']=='cuda':axs[1].barh(gpu.stage,gpu.mean_ms_per_frame,color='#8064ac');axs[1].set_xlabel('ms/frame (CUDA event intervals)')
    else:axs[1].text(.5,.5,'CPU QA only: no CUDA timings',ha='center',va='center',transform=axs[1].transAxes)
    axs[1].set_title('GPU API intervals: separate clock');fig.suptitle('Do not add host wall times and CUDA intervals as a 100% partition');fig.tight_layout();fig.savefig(dst/'OSNet_breakdown.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4));means=runs.groupby('arm')[['pipeline_ms','OSNet_wall_ms']].mean().loc[['bounded','profiled']]
    for ax,col,label in zip(axs,['pipeline_ms','OSNet_wall_ms'],['Full pipeline','Whole appearance stage']):
        vals=means[col];ax.bar(['Bounded','Instrumented'],vals,color=['#8064ac','#198e91']);ax.set_title(label);ax.set_ylabel('ms/frame')
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.3f}',ha='center',va='bottom')
    fig.suptitle('Instrumentation comparison, not an optimization benchmark');fig.tight_layout();fig.savefig(dst/'profiling_overhead.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for scene,q in used[used.repeat==1].groupby('scene'):ax.scatter(q.valid_crops,q.OSNet_wall_ms,s=7,alpha=.22,label=scene)
    ax.set_xlabel('Valid crops/frame');ax.set_ylabel('Whole appearance wall time (ms/frame)');ax.legend();fig.tight_layout();fig.savefig(dst/'OSNet_vs_crops.png',dpi=170);plt.close(fig)
    top_cpu=cpu[cpu.stage!='scatter'].sort_values('mean_ms_per_frame',ascending=False).iloc[0]
    report=f"# Bounded V138 OSNet profile\n\nExact outputs and native accuracy: PASS. Device: {protocol['device']}; FP32; original batch64 ceiling/tails; correctness seeds: {protocol['proof_seeds']}; timing seeds: {protocol['timing_seeds']}; repeats: {protocol['repeats']}.\n\n"
    report+=f"Largest measured CPU preprocessing stage: **{top_cpu.stage}**, {top_cpu.mean_ms_per_frame:.3f} ms/frame. Total measured CPU preprocessing: {used.CPU_preprocess_wall_ms.mean():.3f} ms/frame. Whole instrumented appearance wall time: {used.OSNet_wall_ms.mean():.3f} ms/frame.\n\n"
    if protocol['device']=='cuda':
        top=gpu.sort_values('mean_ms_per_frame',ascending=False).iloc[0];h=float(host[host.stage=='D2H'].mean_ms_per_frame.iloc[0]);g=float(gpu[gpu.stage=='D2H'].mean_ms_per_frame.iloc[0])
        report+=f"Largest measured CUDA API interval: **{top.stage}**, {top.mean_ms_per_frame:.3f} ms/frame. D2H host-call wall time is {h:.3f} ms/frame, while its CUDA event interval is {g:.3f} ms/frame. The synchronous .cpu() call can wait for preceding inference, so its host wall time must not be called pure transfer time.\n\n"
    else:report+='**CPU workflow validation only. No T4 CUDA-event bottleneck conclusion is available from this run.**\n\n'
    report+=f"Observed profiled-minus-baseline pipeline delta: {delta.pipeline_ms_profile_delta.mean():+.3f} ms/frame ({delta.pipeline_ms_profile_delta_pct.mean():+.2f}% mean paired change). Appearance-stage delta: {delta.OSNet_wall_ms_profile_delta.mean():+.3f} ms/frame. CUDA event readout outside pipeline timers: {used.event_readout_cpu_wall_ms.mean():.3f} ms/frame. Small or negative deltas reflect measurement variation as well as instrumentation; do not claim a speed improvement.\n\n"
    report+='''CPU crop/RGB/PIL resize/NumPy normalization/layout/stack/scatter stages use wall-clock time. H2D/forward/L2/D2H CUDA events use the current stream and are resolved after the normal outer synchronization, outside pipeline timers. Events are preinitialized and reused. No new per-stage synchronize or nonblocking copy/pinning is introduced. Event intervals may contain dispatch/staging gaps, so they are API intervals, not exclusive kernel/DMA execution. Host API wall times and device intervals overlap; do not add them into a 100% stacked partition. CPU preprocessing runs before these batch GPU operations; the two separate breakdowns identify candidate bottlenecks without inventing a complete mixed-clock decomposition.

Both arms are the original bounded V138, without the CUDA cleanup variant. Weights, detector/OSNet expressions, six motion maps, EMA/gallery, aliases, gates, lifecycle and learned decisions remain frozen. The instrumented preprocess uses the literal same cv2/PIL interpolation, float32 NumPy expressions and original per-crop/batch order. Proof compares all fresh model-used values, full queries, motion/association state and predictions. Metrics are recomputed after forward lock with native whole-sequence TrackEval, not frame-chunk metric averages.

The instrumented path is a diagnostic, not a new faster model. Use uninstrumented measurements for final deployment speed. Profiling overhead in the pipeline is reported separately from event readout; loading, operator/event warmup, exports, logs and GT evaluation are excluded from frame timers. Memory peaks are diagnostic and may be perturbed by instrumentation. The three scenes are already-used MOT17 development data, not independent validation; DanceTrack0016/0020 are not accessed. Two repeats are descriptive, not statistical significance. Original model/checkpoint storage is unchanged.

Sources for timing interpretation: [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html), [PyTorch asynchronous CUDA execution](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution).
'''
    (dst/'REPORT.md').write_text(report);base.save(dst/'CHECKS.json',dict(outputs_exact=True,independent_fresh_neural_values_exact=True,native_accuracy_exact=True,profile_accounting_valid=True,pairs=pairs,protocol=protocol))
    print(report,flush=True);print('PROFILE SUMMARY READY:',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)

"""Validate the whole protocol, then report measured savings without guarantees."""
from common_bounded import *
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def completed(path):
    path=Path(path);p=json.loads((path/'STARTED.json').read_text());d=json.loads((path/'COMPLETE.json').read_text())
    assert not (path/'FAILURE.json').exists()
    assert_plan(path,p)
    assert (path/'EVALUATION_COMPLETE.json').exists()
    for r in d['files']:assert base.digest(path/r['path'])==r['sha256']
    return p,d

def main(root):
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text());proof=root/'proof'
    pp,pd_=completed(proof);assert pd_['equivalence_passed'] and pd_['all_model_inputs_exact'] and pd_['all_outputs_exact']
    assert pp['device']==protocol['device'] and pp['mode']=='fresh' and pd_['independent_fresh_detections_P3_OSNet_exact']
    assert protocol['precision']=='FP32' and protocol['OSNet_max_batch']==64
    assert pp['scenes']==protocol['scenes'] and pp['max_frames']==protocol['max_frames'] and pp['seeds']==protocol['proof_seeds']
    metrics=pd.read_csv(proof/'tracking/full/metrics.csv');columns=[c for c in metrics if c not in ['sequence','variant']]
    for seed in protocol['proof_seeds']:
        a=metrics[metrics.variant==f'bounded_s{seed}'].sort_values('sequence');b=metrics[metrics.variant==f'cleanup_s{seed}'].sort_values('sequence')
        assert a.sequence.tolist()==b.sequence.tolist()
        assert np.array_equal(a[columns].values,b[columns].values),'Native accuracy metrics changed.'
    summaries=[];traces=[];msamples=[];pairchecks=[]
    for repeat in range(1,protocol['repeats']+1):
        for seed in protocol['timing_seeds']:
            inputs={};outputs={}
            for arm in ['bounded','cleanup']:
                path=root/f'repeat_{repeat}'/f'{arm}_s{seed}';p,d=completed(path)
                assert p['device']==protocol['device'] and p['seeds']==[seed] and p['arm']==arm
                assert p['scenes']==protocol['scenes'] and p['max_frames']==protocol['max_frames'] and p['warmup']==protocol['warmup']
                assert d['all_outputs_exact_to_proof'] and d['equivalence_proof_sha256']==base.digest(proof/'COMPLETE.json')
                t=pd.read_csv(path/'timing_trace.csv');m=pd.read_csv(path/'memory_samples.csv');inputs[arm]=json.loads((path/'input_streams.json').read_text());outputs[arm]=d['files']
                expected=sum(min(protocol['max_frames'],r['frames']) if protocol['max_frames'] else r['frames'] for r in M['inputs'] if r['scene'] in protocol['scenes'])
                assert len(t)==expected and t[['scene','frame']].drop_duplicates().shape[0]==expected
                for scene in protocol['scenes']:
                    tt=t[t.scene==scene];assert tt.frame.tolist()==list(range(1,len(tt)+1))
                    mm=m[m.scene==scene];assert mm.frame.iloc[-1]==len(tt)
                if arm in ['bounded','cleanup']:
                    assert m.max_track_records.max()<=2 and m.max_stream_records.max()<=2 and m.max_context_records.max()<=12
                t['repeat']=repeat;m['repeat']=repeat;traces.append(t);msamples.append(m)
                used=t[t.in_summary==True];rec=dict(repeat=repeat,seed=seed,arm=arm,frames=len(t),timed_frames=len(used),pipeline_ms=used.pipeline_wall_ms.mean(),tracking_ms=used.tracking_only_ms.mean(),OSNet_ms=used.OSNet_ms.mean(),YOLO_ms=used.YOLO_NMS_ms.mean(),pipeline_p50_ms=used.pipeline_wall_ms.median(),pipeline_p95_ms=used.pipeline_wall_ms.quantile(.95))
                for k in ['retained_CPU_bytes','retained_CUDA_bytes','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes']:rec[k]=int(m[k].max())
                rec['FPS']=1000/rec['pipeline_ms'];summaries.append(rec)
                native=pd.read_csv(path/'tracking/full/metrics.csv');ref=metrics[metrics.variant==f'{arm}_s{seed}'].sort_values('sequence')
                assert native.sort_values('sequence').sequence.tolist()==ref.sequence.tolist()
                assert np.array_equal(native.sort_values('sequence')[columns].values,ref[columns].values)
            assert [{k:v for k,v in r.items() if k!='method'} for r in inputs['bounded']]==[{k:v for k,v in r.items() if k!='method'} for r in inputs['cleanup']],'Different detection/appearance input streams.'
            for x,y in zip(outputs['bounded'],outputs['cleanup']):assert Path(x['path']).name==Path(y['path']).name and x['sha256']==y['sha256']
            pairchecks.append(dict(repeat=repeat,seed=seed,inputs_exact=True,predictions_exact=True,native_metrics_exact=True))
    dst=root/'summary';dst.mkdir(exist_ok=True);runs=pd.DataFrame(summaries);tr=pd.concat(traces);mem=pd.concat(msamples)
    runs.to_csv(dst/'run_comparison.csv',index=False);metrics.to_csv(dst/'accuracy_all_seeds.csv',index=False);mem.to_csv(dst/'memory_samples.csv',index=False);pd.DataFrame(pairchecks).to_csv(dst/'pair_checks.csv',index=False)
    measure_cols=['pipeline_ms','tracking_ms','OSNet_ms','YOLO_ms','retained_CPU_bytes','retained_CUDA_bytes','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes']
    a=runs[runs.arm=='bounded'].set_index(['repeat','seed']);b=runs[runs.arm=='cleanup'].set_index(['repeat','seed']);pairs=[]
    for key in a.index:
        r=dict(repeat=key[0],seed=key[1])
        for col in measure_cols:
            r[col+'_delta']=b.loc[key,col]-a.loc[key,col];r[col+'_saving_pct']=100*(a.loc[key,col]-b.loc[key,col])/a.loc[key,col] if a.loc[key,col] else 0
        pairs.append(r)
    delta=pd.DataFrame(pairs);delta.to_csv(dst/'paired_deltas.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#8761a8','#158d8b'];means=runs.groupby('arm')[measure_cols].mean().loc[['bounded','cleanup']]
    fig,axs=plt.subplots(1,4,figsize=(16,4))
    for ax,col,label,scale in zip(axs,['pipeline_ms','OSNet_ms','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes'],['Full pipeline (ms/frame)','OSNet stage (ms/frame)','CUDA peak allocated (MiB)','CUDA peak reserved (MiB)'],[1,1,2**20,2**20]):
        vals=means[col]/scale;ax.bar(['Bounded','Cleanup'],vals,color=colors);ax.set_title(label)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.3f}',ha='center',va='bottom')
    fig.suptitle('Same outputs; measured costs (descriptive paired repeats)');fig.tight_layout();fig.savefig(dst/'cost_comparison.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,len(protocol['scenes']),figsize=(5*len(protocol['scenes']),4),squeeze=False)
    for ax,scene in zip(axs[0],protocol['scenes']):
        for arm,col in zip(['bounded','cleanup'],colors):
            q=mem[(mem.scene==scene)&(mem.seed==protocol['timing_seeds'][0])&(mem.repeat==1)];q=q[q.arm==arm]
            ax.plot(q.frame,q.CUDA_current_allocated_bytes/2**20,label=arm,color=col)
        ax.set_title(scene);ax.set_xlabel('Frame');ax.set_ylabel('Endpoint CUDA allocated (MiB)');ax.legend()
    fig.tight_layout();fig.savefig(dst/'cuda_allocated_trace.png',dpi=170);plt.close(fig)
    conclusion=[]
    for col in measure_cols:
        dd=delta[col+'_delta'];word='lower in every paired run' if (dd<0).all() else ('unchanged in every paired run' if (dd==0).all() else 'mixed or no consistent reduction')
        conclusion.append(f'- {col}: {word}; mean saving {delta[col+"_saving_pct"].mean():.2f}%.')
    report='# Bounded V138 vs CUDA lifetime cleanup\n\nAll checked independent fresh detector/P3/OSNet values, learned tracking inputs, state and predictions are exactly unchanged. Native full-sequence metrics are identical.\n\n'
    report+=f"Device: {protocol['device']}. Correctness seeds: {protocol['proof_seeds']}; timing seeds: {protocol['timing_seeds']}; {protocol['repeats']} paired repeats. FP32, OSNet batch ceiling 64, identical tail batches, no AMP/TF32 or empty_cache.\n\n"
    report+='\n'.join(conclusion)
    report+='\n\nBoth arms start from the previously verified bounded V138, with the same six motion P3 maps, all weights, EMA rules, aliases, thresholds, candidate order and lifecycle. Cleanup only releases detector capture references after the original P3 clone, auxiliary raw predictions after extracting pred, and completed OSNet batches before the next upload. No training, new data or protected DanceTrack 0016/0020 access.\n\nMemory boundaries: CUDA peak allocated and reserved cover each isolated process after operator warmup, measured separately from endpoint retained-state/RSS samples. Allocated may decrease without reserved decreasing because the CUDA allocator caches blocks. The model/checkpoint size is unchanged; this is not a guarantee of lower total GPU process memory or constant memory. CPU/RSS samples are not true guaranteed peaks.\n\nSmall or mixed runtime deltas are descriptive, not evidence of a statistically established speedup. No output tolerance is allowed. Forward results are locked before GT evaluation; native whole-sequence metrics are combined by TrackEval, never averaged over chunks. This uses already-seen development scenes, not independent validation or a fresh official ByteTrack comparison.\n'
    (dst/'REPORT.md').write_text(report);base.save(dst/'CHECKS.json',dict(outputs_exact=True,model_inputs_exact=True,independent_fresh_detections_P3_OSNet_exact=True,native_metrics_exact=True,paired_runs=pairchecks,protocol=protocol,measured_on=protocol['device']))
    print(report,flush=True);print('SUMMARY READY:',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)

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
    assert pp['device']==protocol['device'] and pp['mode']=='fresh'
    assert pp['scenes']==protocol['scenes'] and pp['max_frames']==protocol['max_frames'] and pp['seeds']==protocol['proof_seeds']
    metrics=pd.read_csv(proof/'tracking/full/metrics.csv');columns=[c for c in metrics if c not in ['sequence','variant']]
    for seed in protocol['proof_seeds']:
        a=metrics[metrics.variant==f'V138_s{seed}'].sort_values('sequence');b=metrics[metrics.variant==f'bounded_s{seed}'].sort_values('sequence')
        assert a.sequence.tolist()==b.sequence.tolist()
        assert np.array_equal(a[columns].values,b[columns].values),'Native accuracy metrics changed.'
    summaries=[];traces=[];msamples=[];pairchecks=[]
    for repeat in range(1,protocol['repeats']+1):
        for seed in protocol['timing_seeds']:
            inputs={};outputs={}
            for arm in ['V138','bounded']:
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
                if arm=='bounded':
                    assert m.max_track_records.max()<=2 and m.max_stream_records.max()<=2 and m.max_context_records.max()<=12
                t['repeat']=repeat;m['repeat']=repeat;traces.append(t);msamples.append(m)
                used=t[t.in_summary==True];rec=dict(repeat=repeat,seed=seed,arm=arm,frames=len(t),timed_frames=len(used),pipeline_ms=used.pipeline_wall_ms.mean(),tracking_ms=used.tracking_only_ms.mean(),pipeline_p50_ms=used.pipeline_wall_ms.median(),pipeline_p95_ms=used.pipeline_wall_ms.quantile(.95))
                for k in ['retained_CPU_bytes','retained_CUDA_bytes','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes']:rec[k]=int(m[k].max())
                rec['FPS']=1000/rec['pipeline_ms'];summaries.append(rec)
                native=pd.read_csv(path/'tracking/full/metrics.csv');ref=metrics[metrics.variant==f'{arm}_s{seed}'].sort_values('sequence')
                assert native.sort_values('sequence').sequence.tolist()==ref.sequence.tolist()
                assert np.array_equal(native.sort_values('sequence')[columns].values,ref[columns].values)
            assert [{k:v for k,v in r.items() if k!='method'} for r in inputs['V138']]==[{k:v for k,v in r.items() if k!='method'} for r in inputs['bounded']],'Different detection/appearance input streams.'
            for x,y in zip(outputs['V138'],outputs['bounded']):assert Path(x['path']).name==Path(y['path']).name and x['sha256']==y['sha256']
            pairchecks.append(dict(repeat=repeat,seed=seed,inputs_exact=True,predictions_exact=True,native_metrics_exact=True))
    dst=root/'summary';dst.mkdir(exist_ok=True);runs=pd.DataFrame(summaries);tr=pd.concat(traces);mem=pd.concat(msamples)
    runs.to_csv(dst/'run_comparison.csv',index=False);metrics.to_csv(dst/'accuracy_all_seeds.csv',index=False);mem.to_csv(dst/'memory_samples.csv',index=False);pd.DataFrame(pairchecks).to_csv(dst/'pair_checks.csv',index=False)
    measure_cols=['pipeline_ms','tracking_ms','retained_CPU_bytes','retained_CUDA_bytes','RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes']
    a=runs[runs.arm=='V138'].set_index(['repeat','seed']);b=runs[runs.arm=='bounded'].set_index(['repeat','seed']);pairs=[]
    for key in a.index:
        r=dict(repeat=key[0],seed=key[1])
        for col in measure_cols:
            r[col+'_delta']=b.loc[key,col]-a.loc[key,col];r[col+'_saving_pct']=100*(a.loc[key,col]-b.loc[key,col])/a.loc[key,col] if a.loc[key,col] else 0
        pairs.append(r)
    delta=pd.DataFrame(pairs);delta.to_csv(dst/'paired_deltas.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#8761a8','#158d8b'];means=runs.groupby('arm')[measure_cols].mean().loc[['V138','bounded']]
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,col,label,scale in zip(axs,['pipeline_ms','tracking_ms','retained_CPU_bytes'],['Full pipeline (ms/frame)','Tracking incl. compaction (ms/frame)','Sampled retained CPU state (MiB)'],[1,1,2**20]):
        vals=means[col]/scale;ax.bar(['V138','Bounded'],vals,color=colors);ax.set_title(label)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.3f}',ha='center',va='bottom')
    fig.suptitle('Same outputs; measured costs (descriptive paired repeats)');fig.tight_layout();fig.savefig(dst/'cost_comparison.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,len(protocol['scenes']),figsize=(5*len(protocol['scenes']),4),squeeze=False)
    for ax,scene in zip(axs[0],protocol['scenes']):
        for arm,col in zip(['V138','bounded'],colors):
            q=mem[(mem.scene==scene)&(mem.seed==protocol['timing_seeds'][0])&(mem.repeat==1)];q=q[q.arm==arm]
            ax.plot(q.frame,q.retained_CPU_bytes/2**20,label=arm,color=col)
        ax.set_title(scene);ax.set_xlabel('Frame');ax.set_ylabel('Retained CPU state (MiB)');ax.legend()
    fig.tight_layout();fig.savefig(dst/'retained_state_growth.png',dpi=170);plt.close(fig)
    conclusion=[]
    for col in measure_cols:
        dd=delta[col+'_delta'];word='lower in every paired run' if (dd<0).all() else ('unchanged in every paired run' if (dd==0).all() else 'mixed or no consistent reduction')
        conclusion.append(f'- {col}: {word}; mean saving {delta[col+"_saving_pct"].mean():.2f}%.')
    report='''# V138 bounded-history comparison\n\nAll checked outputs, neural inputs, live tracking state and native whole-sequence accuracy metrics are exactly unchanged.\n\n'''
    report+=f"Device: {protocol['device']}. Correctness seeds: {protocol['proof_seeds']}. Timing seeds: {protocol['timing_seeds']}; {protocol['repeats']} paired repeats. Full-sequence native metrics are combined by TrackEval, never averaged over frame chunks.\n\n"
    report+='\n'.join(conclusion)
    report+='''\n\nMemory boundaries differ: retained CPU/CUDA online state is recursively de-duplicated at sampled endpoints; process RSS is sampled; CUDA allocator peaks include model/tensor allocations. Neither sampled retained state nor RSS is a guaranteed true peak. No claim of smaller model weights or on-disk checkpoint storage.\n\nThe six P3 maps, original EMA/high galleries, all parameters, aliases, lifecycle, thresholds and biases are unchanged. Track history is capped at 2, stream history at 2 with a separate exact total count, context history at 12; ineligible retired raw-ID histories are removed after current-frame decisions. Decoder alias metadata can still grow. This is not a constant-memory guarantee for the whole tracker. Audit-only recent_refs is shortened and excluded from neural-input equivalence; predictions and model-used values are checked exactly.\n\nRuntime repeats are descriptive and affected by GPU scheduling/thermals. A small or mixed difference is inconclusive. This is an engineering comparison on already-used MOT17 development scenes, not independent validation or a new training result. Protected DanceTrack 0016/0020 are not read.\n'''
    (dst/'REPORT.md').write_text(report);base.save(dst/'CHECKS.json',dict(outputs_exact=True,model_inputs_exact=True,native_metrics_exact=True,paired_runs=pairchecks,protocol=protocol,measured_on=protocol['device']))
    print(report,flush=True);print('SUMMARY READY:',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)

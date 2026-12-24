"""Aggregate independent complete runs; do not average chunk-level IDF1/HOTA."""
from pathlib import Path
import argparse,json,csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def summarize(root):
    root=Path(root);rows=[];accuracies=[];memories=[];streams=[];archives=[]
    for complete in sorted(root.rglob('COMPLETE.json')):
        out=complete.parent
        if 'smoke' in out.parts or any('smoke' in p for p in out.parts):continue
        if not (out/'EVALUATION_COMPLETE.json').exists():continue
        plan=json.loads((out/'STARTED.json').read_text());trace=pd.read_csv(out/'timing_trace.csv');trace=trace[trace['in_summary'].astype(str).str.lower()=='true']
        env=json.loads((out/'environment.json').read_text())
        repeat=next((p for p in out.parts if p.startswith('repeat_')),'unspecified')
        for method,g in trace.groupby('method'):
            row=dict(run=str(out.relative_to(root)),repeat=repeat,device=plan['device'],input_mode=plan['mode'],method=method,frames=len(g),GPU=env.get('GPU','CPU'))
            for k in ['prep_ms','YOLO_NMS_ms','OSNet_ms','motion_ms','raw_tracker_ms','relink_ms','tracking_only_ms','pipeline_wall_ms']:
                row[k+'_mean']=g[k].mean();row[k+'_p50']=g[k].median();row[k+'_p95']=g[k].quantile(.95)
            row['measured_pipeline_FPS']=1000/row['pipeline_wall_ms_mean'];rows.append(row)
        a=pd.read_csv(out/'tracking/full/combined_metrics.csv');a['run']=str(out.relative_to(root));a['repeat']=repeat;a['device']=plan['device'];a['input_mode']=plan['mode'];accuracies.extend(a.to_dict('records'))
        m=pd.read_csv(out/'memory_samples.csv')
        for method,g in m.groupby('method'):
            memories.append(dict(run=str(out.relative_to(root)),repeat=repeat,device=plan['device'],input_mode=plan['mode'],method=method,RSS_max_sample_MiB=g['RSS_sample_bytes'].max()/2**20,CUDA_peak_allocated_MiB=g['CUDA_peak_allocated_bytes'].max()/2**20,CUDA_peak_reserved_MiB=g['CUDA_peak_reserved_bytes'].max()/2**20))
        for x in json.loads((out/'input_streams.json').read_text()):streams.append(dict(run=str(out.relative_to(root)),repeat=repeat,device=plan['device'],input_mode=plan['mode'],**x))
        a=pd.read_csv(out/'archive_comparison.csv');a['run']=str(out.relative_to(root));archives.extend(a.to_dict('records'))
    if not rows:raise RuntimeError('No completed evaluated benchmark runs found')
    dest=root/'summary';dest.mkdir(exist_ok=True)
    timing=pd.DataFrame(rows);accuracy=pd.DataFrame(accuracies);memory=pd.DataFrame(memories);st=pd.DataFrame(streams)
    timing.to_csv(dest/'runtime_per_complete_run.csv',index=False);accuracy.to_csv(dest/'accuracy_per_complete_run.csv',index=False);memory.to_csv(dest/'memory_per_complete_run.csv',index=False);st.to_csv(dest/'input_stream_hashes.csv',index=False);pd.DataFrame(archives).to_csv(dest/'CPU_archive_equivalence.csv',index=False)
    checks=[]
    for keys,g in st.groupby(['repeat','device','input_mode','scene']):
        same=g['detection_stream_sha256'].nunique()==1
        checks.append(dict(repeat=keys[0],device=keys[1],input_mode=keys[2],scene=keys[3],same_detections_all_methods=bool(same)))
        if not same:raise AssertionError(f'Methods received different detections: {keys}')
    pd.DataFrame(checks).to_csv(dest/'shared_detection_checks.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    for ax,key,title in zip(axes,['pipeline_wall_ms_mean','tracking_only_ms_mean','YOLO_NMS_ms_mean'],['Pipeline wall time (see input mode)','Tracking only','YOLO + NMS']):
        t=timing.groupby(['device','input_mode','method'])[key].mean();labels=[f'{device}\n{mode}\n{method.replace("Official_ByteTrack","Official").replace("V138_s20261203","V138 primary")}' for device,mode,method in t.index]
        ax.bar(range(len(t)),t.values,color=['#087f8c' if i[0]=='cuda' else '#78879b' for i in t.index]);ax.set_xticks(range(len(t)),labels,fontsize=7);ax.set_title(title);ax.set_ylabel('ms/frame; lower is faster');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('V138 vs official ByteTrack — frozen settings, same Colab machine',fontweight='bold');fig.tight_layout();fig.savefig(dest/'runtime_comparison.png',dpi=180);plt.close(fig)
    a=accuracy.groupby(['device','input_mode','variant'])[['FN','FP','IDSW','IDF1','HOTA','Frag']].mean().reset_index()
    a.to_csv(dest/'accuracy_repeat_means.csv',index=False)
    lines=['# Colab benchmark results','','Whole sequences were evaluated before repeats were summarized. IDF1/HOTA are not averages over frame chunks. Repeats are descriptive, not independent accuracy samples.','','## Accuracy (mean of complete-run metrics)','','```',a.to_string(index=False),'```','','## Timing per complete run','','```',timing[['repeat','device','input_mode','method','pipeline_wall_ms_mean','tracking_only_ms_mean','measured_pipeline_FPS']].to_string(index=False),'```','','## Interpretation','','- All neural modules use CUDA in CUDA runs; original Kalman, assignment, preprocessing and GT evaluation use CPU.','- Fresh mode measures actual every-frame YOLO/OSNet inference. Official ByteTrack has no OSNet cost.','- Fixed mode uses original cached boxes/descriptors; its pipeline excludes OSNet and is not fresh full-system inference.','- Cross-device fresh outputs can differ numerically. Shared-detection checks guarantee fairness within each backend/repeat.','- CUDA memory peaks are PyTorch allocation/reservation peaks; CPU RSS is only sampled.','- This is development-set comparison using the custom YOLO checkpoint, not the original paper detector benchmark.','- GPU acceleration does not by itself establish better tracking accuracy.','- GPU utilization is workload-dependent. No extra/artificial work was added to inflate it.']
    (dest/'REPORT.md').write_text('\n'.join(lines));print('SAVED',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);summarize(p.parse_args().root)

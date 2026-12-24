from pathlib import Path
import json,hashlib,shutil,sys,csv
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent; R=ROOT/'received'; OUT=ROOT/'verified';OUT.mkdir(exist_ok=True)
def read(path):return pd.read_csv(path)
runs=sorted(p.parent for p in R.glob('repeat_*/fresh/cuda/*/COMPLETE.json'))
times=[];mem=[];accur=[];streams=[];pairs=[];CPU=[];total=0
for run in runs:
 p=json.loads((run/'STARTED.json').read_text());done=json.loads((run/'COMPLETE.json').read_text());env=json.loads((run/'environment.json').read_text());total+=done['seconds'];rep=run.relative_to(R).parts[0]
 t=read(run/'timing_trace.csv');t=t[t['in_summary'].astype(str).str.lower()=='true'];assert len(t)==2757
 method=p['methods'][0];a=read(run/'tracking/full/combined_metrics.csv').iloc[0].to_dict();accur.append(dict(repeat=rep,method=method,**a))
 row=dict(repeat=rep,method=method,frames=len(t))
 for c in ['prep_ms','YOLO_NMS_ms','OSNet_ms','motion_ms','raw_tracker_ms','relink_ms','tracking_only_ms','pipeline_wall_ms']:row[c]=float(t[c].mean())
 row['FPS']=1000/row['pipeline_wall_ms'];times.append(row)
 m=read(run/'memory_samples.csv');mem.append(dict(repeat=rep,method=method,CUDA_peak_allocated_MiB=m['CUDA_peak_allocated_bytes'].max()/2**20,CUDA_peak_reserved_MiB=m['CUDA_peak_reserved_bytes'].max()/2**20,RSS_max_sample_MiB=m['RSS_sample_bytes'].max()/2**20))
 streams.extend(dict(repeat=rep,**r) for r in json.loads((run/'input_streams.json').read_text()))
 for inp in json.loads((R/'asset_manifest.json').read_text())['inputs']:
  scene=inp['scene'];f=run/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';x=np.loadtxt(f,delimiter=',',ndmin=2)
  old=Path('output/research/v138_official_paper_v142/results/tracking/full_train/MOT17/trackers')/method/'data'/f'{scene}.txt';y=np.loadtxt(old,delimiter=',',ndmin=2)
  assert x.shape==y.shape and np.array_equal(x[:,:2],y[:,:2])
  CPU.append(dict(repeat=rep,method=method,scene=scene,rows=len(x),same_frame_ID_rows=True,byte_exact_array=bool(np.array_equal(x,y)),max_abs_box_difference_px=float(abs(x[:,2:6]-y[:,2:6]).max()),max_abs_score_difference=float(abs(x[:,6]-y[:,6]).max())))
  if rep=='repeat_2':
   first=R/'repeat_1/fresh/cuda'/method/'tracking/full/MOT17/trackers'/method/'data'/f'{scene}.txt';xx=np.loadtxt(first,delimiter=',',ndmin=2);assert np.array_equal(x,xx);pairs.append(dict(method=method,scene=scene,array_exact_between_repeats=True))
  assert len(np.unique(x[:,:2],axis=0))==len(x)
  assert int(x[:,0].min())>=1 and int(x[:,0].max())<=inp['frames']
st=pd.DataFrame(streams)
for scene,g in st.groupby('scene'):assert g['detection_stream_sha256'].nunique()==1
for scene,g in st.dropna(subset=['appearance_stream_sha256']).groupby('scene'):assert g['appearance_stream_sha256'].nunique()==1
accuracy=pd.DataFrame(accur);t=pd.DataFrame(times);m=pd.DataFrame(mem)
keys=['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP','IDFP','IDFN']
for method,g in accuracy.groupby('method'):
 assert all(g[k].nunique()==1 for k in keys)
 old=read('output/research/v138_official_paper_v142/results/tracking/full_train/combined_metrics.csv');old=old[old['variant']==method].iloc[0]
 for k in keys:assert np.isclose(float(old[k]),float(g.iloc[0][k]),rtol=0,atol=1e-10)
mean=t.groupby('method').mean(numeric_only=True).reset_index();mean['FPS']=1000/mean['pipeline_wall_ms'];mean['OSNet_share_pct']=mean['OSNet_ms']/mean['pipeline_wall_ms']*100
mm=m.groupby('method').agg({'CUDA_peak_allocated_MiB':'max','CUDA_peak_reserved_MiB':'max','RSS_max_sample_MiB':'max'}).reset_index()
a=accuracy.groupby('method')[keys].first().reset_index()
for name,df in [('runtime_recomputed.csv',t),('runtime_repeat_means.csv',mean),('memory_recomputed.csv',m),('memory_repeat_maxima.csv',mm),('accuracy_verified.csv',a),('CPU_output_comparison.csv',pd.DataFrame(CPU)),('repeat_output_checks.csv',pd.DataFrame(pairs))]:df.to_csv(OUT/name,index=False)
primary=mean[mean['method']=='V138_s20261203'].iloc[0];off=mean[mean['method']=='Official_ByteTrack'].iloc[0]
summary=dict(GPU='Tesla T4',full_runs=8,repeats=2,frames_per_run=2787,timing_frames_per_run=2757,total_replay_seconds=total,CPU_control=False,same_detections_all_methods_and_repeats=True,same_appearance_descriptors_all_seeds_and_repeats=True,all12_prediction_arrays_exact_between_repeats=True,all24_frame_ID_row_arrays_identical_to_CPU_archive=True,CPU_box_coordinates_not_byte_identical=True,max_CPU_box_coordinate_difference_px=max(r['max_abs_box_difference_px'] for r in CPU),all_accuracy_metrics_match_CPU_reference=True,primary=primary.to_dict(),official=off.to_dict(),primary_pipeline_time_ratio=float(primary['pipeline_wall_ms']/off['pipeline_wall_ms']),primary_OSNet_share_pct=float(primary['OSNet_share_pct']),memory=mm.to_dict('records'))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

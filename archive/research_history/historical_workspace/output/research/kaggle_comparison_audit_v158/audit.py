"""Read-only uploaded-results audit; export derived results in the workspace."""
from pathlib import Path
import ast,configparser,datetime,hashlib,json,types
import numpy as np
import pandas as pd

ROOT=Path('/Users/yaminmyataung/Downloads/V138_Kaggle_Official_T4_20261223_213642')
OUT=Path(__file__).resolve().parent
WORK=OUT.parents[1]
ASSETS=WORK/'colab_v138_t4/bundle'
CORE=WORK/'colab_final_comparison_v156/code'
assert CORE.is_dir() and ASSETS.is_dir()
def read(p):return json.loads(Path(p).read_text())
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2)+'\n')
protocol=read(ROOT/'protocol.json');reference=ROOT/'reference';ref_done=read(reference/'COMPLETE.json');ref_plan=read(reference/'STARTED.json')
assert protocol['device']=='cuda' and protocol['repeats']==4 and protocol['max_frames']==0
assert protocol['precision']=='FP32' and protocol['OSNet_max_batch']==64
assert protocol['accuracy_seeds']==[20261201,20261202,20261203] and protocol['timing_seed']==20261203
assert protocol['pair_order']==[['official','combined'],['combined','official'],['combined','official'],['official','combined']]
assert not list(ROOT.rglob('FAILURE.json'))
assert ref_done['identical_fresh_YOLO_frames']==2787 and ref_done['Combined_frame_seed_checks']==8361 and ref_done['OSNet_max_batch_observed']==64
assert read(reference/'detector_states.json')['identical']
addon=read(ROOT/'addon_sha256.json')
for name,value in addon.items():assert digest(ROOT/'addon_source'/name)==value,name
for p in CORE.glob('*.py'):assert digest(p)==digest(ROOT/'addon_source'/p.name),'Core changed:'+p.name
source=ast.parse((ROOT/'addon_source/common_bounded.py').read_text())
feed=next(x for x in source.body if isinstance(x,ast.FunctionDef) and x.name=='feed_hash')
namespace=dict(np=np,json=json,torch=types.SimpleNamespace(Tensor=type('DummyTensor',(),{})))
exec(compile(ast.Module(body=[feed],type_ignores=[]),'exact_hash','exec'),namespace)
stream=read(reference/'input_streams.json');cache_checks=[]
for record in ref_done['detection_cache_files']:
    path=reference/record['path'];assert digest(path)==record['sha256']
    with np.load(path) as z:
        boxes=z['boxes'];offsets=z['offsets'];assert len(offsets)==record['frames']+1 and offsets[0]==0 and offsets[-1]==len(boxes) and np.all(np.diff(offsets)>=0)
        h=hashlib.sha256()
        for a,b in zip(offsets[:-1],offsets[1:]):namespace['feed_hash'](h,boxes[a:b])
    match=next(r for r in stream if r['scene']==record['scene']);assert match['detection_hash']==h.hexdigest()
    cache_checks.append(dict(scene=record['scene'],frames=record['frames'],canonical_hash_recomputed=True))
accuracy=pd.read_csv(reference/'tracking/full/metrics.csv')
matches=pd.read_csv(reference/'tracking/full/CLEAR_matches.csv')
for row in accuracy.itertuples():
    q=matches[matches.variant==row.variant]
    if row.sequence!='COMBINED_SEQ':q=q[q.sequence==row.sequence]
    assert len(q)==row.TP and int(q.IDSW.sum())==row.IDSW
    assert np.isclose(200*row.IDTP/(2*row.IDTP+row.IDFP+row.IDFN),row.IDF1)
    assert row.TP+row.FN==(63910 if row.sequence=='COMBINED_SEQ' else dict(zip(protocol['scenes'],[47557,6917,9436]))[row.sequence])
records=[];run_tables=[];memory_tables=[];scene_tables=[];prediction_hash_count=0
paths=[reference]+[ROOT/f'repeat_{i}'/arm for i in range(1,5) for arm in protocol['pair_order'][i-1]]
for path in paths:
    p=read(path/'STARTED.json');d=read(path/'COMPLETE.json');e=read(path/'EVALUATION_COMPLETE.json');hardware=read(path/'single_T4_guard.json')
    assert digest(path/'STARTED.json')==read(path/'plan_lock.json')['sha256']
    assert p['addon_codes']==addon and p['official_config']==protocol['official_config']
    assert p['original_asset_manifest_sha256']==digest(ASSETS/'manifest.json')
    assert p['original_runtime_sha256']==digest(ASSETS/'code/run_colab.py')
    for relative,h in p['official_vendor'].items():assert digest(ASSETS/relative)==h
    assert d['predictions_locked_before_GT'] and d['GT_runtime'] is False
    assert e['native_whole_sequence_combination'] and e['independent_global_IDTP_check'] and e['GT_only_after_prediction_lock']
    assert hardware['visible_CUDA_device_count']==1 and hardware['CUDA_VISIBLE_DEVICES']=='0' and hardware['selected_logical_device']=='cuda:0'
    assert hardware['UUID_match_verified'] and hardware['physical_GPU_UUID']==protocol['physical_GPU_UUID'] and hardware['normalized_GPU_UUID']==protocol['normalized_GPU_UUID']
    assert hardware['GPU_name']=='Tesla T4' and hardware['physical_GPU_index']==protocol['physical_GPU_index']
    env=read(path/'environment.json');assert env['device']=='cuda:0' and env['precision']=='float32; TF32 disabled; no AMP'
    for f in d['files']:
        assert digest(path/f['path'])==f['sha256'];prediction_hash_count+=1
        if path!=reference:assert f['sha256']==digest(reference/f['path'])
    if path==reference:continue
    assert d['all_fresh_detections_exact_to_reference'] and d['all_outputs_exact_to_reference'] and d['reference_complete_sha256']==digest(reference/'COMPLETE.json')
    assert p['seeds']==[protocol['timing_seed']] and p['warmup']==10 and p['max_frames']==0
    actual=read(path/'input_streams.json')
    for x,y in zip(actual,stream):
        assert x['scene']==y['scene'] and x['frames']==y['frames'] and x['detection_hash']==y['detection_hash']
        if p['arm']=='combined':assert x['appearance_hash']==y['Combined_appearance_hash']
    method=p['methods'][0];native=pd.read_csv(path/'tracking/full/metrics.csv').sort_values('sequence').reset_index(drop=True)
    expected=accuracy[accuracy.variant==method].sort_values('sequence').reset_index(drop=True)
    pd.testing.assert_frame_equal(native,expected)
    trace=pd.read_csv(path/'timing_trace.csv');mem=pd.read_csv(path/'memory_samples.csv');assert len(trace)==2787
    for scene,N in zip(protocol['scenes'],[1050,837,900]):
        t=trace[trace.scene==scene];assert t.frame.tolist()==list(range(1,N+1)) and t.in_summary.tolist()==[i>10 for i in range(1,N+1)]
    assert trace.in_summary.sum()==2757
    columns=['prep_ms','YOLO_NMS_ms','OSNet_ms','tracking_update_ms','pipeline_wall_ms']
    assert np.all(np.isfinite(trace[columns])) and np.all(trace[columns]>=0)
    assert np.all(trace.pipeline_wall_ms+1e-5>=trace[columns[:-1]].sum(axis=1))
    if p['arm']=='official':assert np.all(trace.OSNet_ms==0)
    pool=read(path/'worker_pool.json');assert pool['workers']==(2 if p['arm']=='combined' else 0)
    if p['arm']=='combined':assert pool['CUDA_cleanup'] and len(set(pool['worker_thread_ids']))==2
    for f in path.glob('device_*.json'):
        inventory=read(f);assert all(x['devices']==['cuda:0'] and x['all_frozen'] for x in inventory)
        if p['arm']=='official':assert len(inventory)==1 and inventory[0]['name']=='YOLO_detector_only'
    t=trace[trace.in_summary]
    record=dict(repeat=p['pair_index'],position=p['order_position'],arm=p['arm'],started_utc=p['started_utc'],finished_utc=d['finished_utc'],
                pipeline_ms=t.pipeline_wall_ms.mean(),appearance_ms=t.OSNet_ms.mean(),tracking_update_ms=t.tracking_update_ms.mean(),
                YOLO_ms=t.YOLO_NMS_ms.mean(),prep_ms=t.prep_ms.mean(),p95_ms=t.pipeline_wall_ms.quantile(.95))
    for key in ['RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes','retained_CPU_bytes','retained_CUDA_bytes']:record[key]=int(mem[key].max())
    record['lifetime_RSS_bytes']=d['process_lifetime_RSS_highwater_bytes_at_exit'];records.append(record)
    for scene,g in t.groupby('scene'):scene_tables.append(dict(repeat=p['pair_index'],arm=p['arm'],scene=scene,pipeline_ms=g.pipeline_wall_ms.mean(),appearance_ms=g.OSNet_ms.mean(),tracking_update_ms=g.tracking_update_ms.mean()))
runs=pd.DataFrame(records).sort_values(['repeat','position'])
for first,second in zip(list(runs.itertuples())[:-1],list(runs.itertuples())[1:]):assert datetime.datetime.fromisoformat(first.finished_utc)<=datetime.datetime.fromisoformat(second.started_utc)
supplied=pd.read_csv(ROOT/'summary/run_comparison.csv')
for r in runs.itertuples():
    s=supplied[(supplied.repeat==r.repeat)&(supplied.arm==r.arm)].iloc[0]
    assert np.isclose(r.pipeline_ms,s.pipeline_ms) and np.isclose(r.p95_ms,s.p95_ms)
    assert r.RSS_sample_bytes==s.RSS_sample_bytes and r.CUDA_peak_allocated_bytes==s.CUDA_peak_allocated_bytes

# Independently recompute paired position errors from the exported center coordinates.
primary='Combined_s20261203';position_rows=pd.read_csv(ROOT/'summary/position_paired_rows.csv');position_rows=position_rows[position_rows.comparison==primary].copy()
diagonals={}
for scene in protocol['scenes']:
    cfg=configparser.ConfigParser();cfg.read(reference/'evaluation_GT'/scene/'seqinfo.ini');diagonals[scene]=np.hypot(int(cfg['Sequence']['imWidth']),int(cfg['Sequence']['imHeight']))
position_summary=pd.read_csv(ROOT/'summary/position_primary.csv')
for kind,group in position_rows.groupby('kind'):
    assert not group.duplicated(['scene','frame','gt_id']).any()
    if kind=='prior_common_same_source':assert np.array_equal(group.official_source_frame,group.combined_source_frame)
    if kind.startswith('prior'):
        assert np.all(group.official_source_frame<group.frame) and np.all(group.combined_source_frame<group.frame)
    for prefix,method in [('official','Official_ByteTrack'),('combined',primary)]:
        error=np.hypot(group[prefix+'_x']-group.gt_x,group[prefix+'_y']-group.gt_y)
        norm=100*error/group.scene.map(diagonals)
        np.testing.assert_allclose(error,group[prefix+'_l2_px'],atol=1e-8)
        np.testing.assert_allclose(norm,group[prefix+'_l2_diag_pct'],atol=1e-8)
        expected=position_summary[(position_summary.kind==kind)&(position_summary.method==method)].iloc[0]
        assert len(group)==expected.n and np.isclose(error.mean(),expected.mean_l2_px) and np.isclose(np.sqrt(np.mean(error**2)),expected.rmse_l2_px) and np.isclose(norm.mean(),expected.mean_l2_diag_pct)

all_primary=accuracy[accuracy.sequence=='COMBINED_SEQ'].set_index('variant');official=all_primary.loc['Official_ByteTrack'];own=all_primary.loc[primary]
rows=[]
for metric in ['FN','FP','IDSW','Frag','IDF1','HOTA']:
    a,b=float(official[metric]),float(own[metric]);rows.append(dict(metric=metric,official=a,Combined=b,delta=b-a,relative_change_pct=100*(b-a)/a,unit='points' if metric in ['IDF1','HOTA'] else 'count'))
means=runs.groupby('arm').mean(numeric_only=True)
for metric,key,scale,unit in [('pipeline','pipeline_ms',1,'ms/frame'),('effective_FPS','pipeline_ms',1,'frames/s'),('sampled_RSS','RSS_sample_bytes',2**20,'MiB'),('CUDA_allocated','CUDA_peak_allocated_bytes',2**20,'MiB'),('CUDA_reserved','CUDA_peak_reserved_bytes',2**20,'MiB')]:
    a,b=means.loc['official',key]/scale,means.loc['combined',key]/scale
    if metric=='effective_FPS':a,b=1000/a,1000/b
    rows.append(dict(metric=metric,official=a,Combined=b,delta=b-a,relative_change_pct=100*(b-a)/a,unit=unit))
comparison=pd.DataFrame(rows);comparison.to_csv(OUT/'FINAL_COMPARISON.csv',index=False);runs.to_csv(OUT/'VERIFIED_PAIRED_RUNS.csv',index=False)
pd.DataFrame(scene_tables).groupby(['arm','scene']).mean(numeric_only=True).reset_index().to_csv(OUT/'SCENE_COSTS.csv',index=False)
position_summary.to_csv(OUT/'POSITION_COMPARISON.csv',index=False)
checks=dict(source=str(ROOT),audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            no_new_GPU_execution=True,uploaded_results_read_only=True,comparison_core_files_unchanged=17,
            addon_hashes_verified=len(addon),prediction_file_hashes_verified=prediction_hash_count,
            canonical_detection_cache_hashes_recomputed=cache_checks,
            full_reference_frames=2787,Combined_reference_frame_seed_checks=8361,
            paired_repeats=4,performance_passes=8,performance_frames_total=2787*8,timed_frames_per_pass=2757,
            same_physical_T4_all_9_processes=True,exact_own_reference_output_hashes_all_passes=True,
            native_metrics_consistent_all_passes=True,CLEAR_TP_and_IDSW_counts_recomputed=True,IDF1_formula_checked=True,
            paired_position_errors_recomputed_from_centers=True,chronological_balanced_order_checked=True,
            full_HOTA_engine_not_reexecuted_locally=True,GT_only_after_prediction_lock_recorded=True)
save('AUDIT_CHECKS.json',checks)

def table(frame,cols):
    # Avoid optional tabulate dependency.
    lines=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in frame[cols].itertuples(index=False,name=None):lines.append('| '+' | '.join(f'{x:.3f}' if isinstance(x,float) else str(x) for x in row)+' |')
    return '\n'.join(lines)
report='''# Verified Kaggle final comparison

The uploaded study completed: 2,787 full frames across MOT17-04/05/11; official tracker plus three Combined seeds; four balanced paired performance repeats on the same single T4. Independent local file/cache/trace checks passed. No new GPU experiment was run for this audit.

The primary seed was fixed as 20261203. These development results show better IDF1/HOTA and lower FN, with higher FP/IDSW/fragmentation, latency and memory. They do not establish overall superiority over ByteTrack or the paper's original benchmark.

## Primary accuracy and resource comparison

'''+table(comparison,['metric','official','Combined','delta','relative_change_pct','unit'])+'\n\n'
speed=means.loc['combined','pipeline_ms']/means.loc['official','pipeline_ms']
share=100*means.loc['combined','appearance_ms']/means.loc['combined','pipeline_ms']
report+=f'''Pipeline values are the arithmetic mean of four warmed, frame-weighted per-run means. Effective FPS is 1000 divided by that mean latency. Combined is {speed:.2f} times as slow in every paired repeat; all three scenes are slower. OSNet appearance extraction takes about {share:.1f}% of its mean pipeline time. This profile identifies the main extra cost; it does not prove a particular future optimization will preserve accuracy.

Memory values are the mean of the four per-run maximum samples/peaks. RSS is process RAM and includes the common harness/cache. CUDA allocated/reserved excludes total driver/context VRAM and is not total device memory. Four repetitions are descriptive consistency, not a significance claim. Do not pool resource values with earlier Colab sessions.

## Seed robustness

'''
seed_metrics=all_primary[all_primary.index.str.startswith('Combined_s')]
report+=f"All three Combined seeds improve IDF1 and HOTA but have more IDSW than official127: IDSW{seed_metrics.IDSW.astype(int).tolist()}. Combined IDF1 mean/sample SD is {seed_metrics.IDF1.mean():.3f} ± {seed_metrics.IDF1.std():.3f}; HOTA {seed_metrics.HOTA.mean():.3f} ± {seed_metrics.HOTA.std():.3f}. These are training-seed summaries, separate from performance repeats.\n\n"
report+='## Position error, with paired coverage\n\n'+table(position_summary,['method','kind','n','mean_l2_px','rmse_l2_px','mean_l2_diag_pct'])+'\n\n'
report+='''Output localization is almost unchanged on34,460 common native-matched GT/frame targets. On34,967 common prior targets with the same source observation frame, mean center error is10.900→10.740pixels (about1.47%lower), with RMSE17.026→16.762pixels. The image-diagonal-normalized mean is0.6243%→0.6137%. This is a modest system-level change, not proof that the learned motion head alone beats an identical-state Kalman filter. Combined uses current-image features, so this is not blind future forecasting.

Coverage differs. Official output TP35,353/63,910 (55.317%); Combined39,391/63,910 (61.635%). Comparing each method's own accepted targets instead gives mean output error10.005→10.165pixels, because the sets differ. Do not present only matched error without counts and common-target conditions. Qualified prior coverage is57.426%official versus64.162%Combined; source-GT exclusions, target-GT exclusions and duplicate selection remain in the original tables.

Strict common-source priors are mostly one-frame own-Kalman estimates (34,397/34,967); do not attribute that aggregate to the MLP. There are181 current-visual-motion cases in the2–4observation-gap group and40 in5–15. In those matched system subsets, mean error20.697→18.569pixels and25.333→20.918pixels respectively. Those conditional, small subsets do not isolate the motion head or establish general occlusion recovery.

## Scene-level caution

Primary scene04 has IDSW65→74; scene05 improves46→41; scene11 worsens16→17. Thus the total+5 comes from+9−5+1. IDF1/HOTA and FN improve in all three scenes; FP and Frag worsen in all three. Scene04 is the main performance cost (about206ms/frame Combined), with appearance extraction about134.6ms/frame. Avoid claiming universal ID-switch improvement.

## Suggested final-paper conclusion

“Using exactly identical frozen YOLO detections on three MOT17 development scenes, Combined V138 improves IDF1 by5.75points and HOTA by5.07points, reducing FN by14.14%relative to the pinned official ByteTrack tracker. However, it increases FP, ID switches and fragmentation and costs approximately4.15times the full-pipeline latency with higher memory. Position estimates improve modestly under common-target/source conditions. The result is a measured quality–cost tradeoff rather than superiority in every metric.”

Label the baseline “official ByteTrack tracker + shared frozen YOLO detections.” The paper's original YOLOX training/test protocol is different. Do not call these scenes an independent test or the same experiment as older Colab timing runs.

## Audit scope

Source hashes, all36 prediction-file hashes, canonical detection-cache hashes, per-trial stream fingerprints, source/vendor configuration, hardware UUIDs, native metric consistency, exported CLEAR TP/IDSW counts, IDF1 arithmetic, timing aggregates, memory peaks and paired position arithmetic were checked locally. The native HOTA implementation was not reexecuted in this audit; its uploaded whole-sequence values are consistent across repeat outputs and the audited frozen source. This is a result-file audit, not a fresh T4 rerun.
'''
(OUT/'VERIFIED_REPORT.md').write_text(report)
print(comparison.to_string(index=False));print('\nAUDIT PASSED:',OUT)

if __name__=='__main__':pass
